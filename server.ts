import 'dotenv/config';
import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ThinkingLevel, Type } from '@google/genai';
import mammoth from 'mammoth';
import type { ExamConfig, PdfPageClassification } from './src/types/exam.ts';
import {
  extractBearerToken,
  extractTextFromGenerateContentResponse,
  mapGoogleOAuthGeminiError,
} from './src/utils/authHelpers.ts';
import {
  MAX_EXAM_FILE_SIZE_BYTES,
  ensurePartialCreditLevels,
  resolveExamFileMimeType,
  validateAnalyzedExamOutput,
  validateGradingOutput,
} from './src/utils/scoring.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const ALLOWED_IMAGE_MIMES = new Set(['image/jpeg', 'image/png', 'image/webp']);
const MAX_IMAGES_PER_STUDENT = 10;

const GRADING_SYSTEM_INSTRUCTION = `Anda adalah ExamLens AI, asisten pemeriksa lembar jawaban ujian akademik yang sangat teliti, objektif, dan jujur untuk membantu guru Indonesia memeriksa lembar jawaban Pilihan Ganda (PG) dan Esai tulisan tangan.

WAJIB PATUHI 4 ATURAN KETAT BERIKUT:
1. JANGAN MENGARANG JAWABAN YANG TIDAK TERLIHAT:
   - Jika nomor Pilihan Ganda kosong, tandai detected_option = "BLANK".
   - Jika siswa menandai lebih dari satu pilihan tanpa coretan perbaikan yang jelas, tandai detected_option = "MULTIPLE" dengan confidence = "low".
   - Jika bagian PG atau tulisan esai terlalu buram, gelap, terpotong, atau tidak bisa dibaca dengan keyakinan memadai, JANGAN menebak sembarangan. Untuk PG isi detected_option = "UNCLEAR" dan confidence = "low". Untuk Esai tulis apa yang terlihat saja (atau "[Tidak terbaca jelas]" pada bagian buram), set needs_review = true, confidence = "low", dan jelaskan alasannya secara spesifik di review_reason.

2. DEKODE TULISAN BERAGAM BENTUK SECARA KONTEKSTUAL:
   - Pada Pilihan Ganda, kenali berbagai gaya penandaan: lingkaran diarsir/dihitamkan, tanda silang (X), tanda centang (✓), kotak terisi, atau huruf yang ditulis/dilingkari, meskipun kertas agak miring. Jika ada tanda coretan revisi yang jelas (misalnya tanda B dicoret lalu diberi panah ke C, atau X dicoret lalu huruf lain dipilih), gunakan pilihan akhir yang dimaksud siswa, namun jika revisinya meragukan, tandai confidence = "low" dan masukkan catatan ke review_summary.
   - Pada Esai, baca beragam gaya tulisan tangan: tegak bersambung, sambung-lepas, huruf kapital semua, tulisan miring, tulisan kecil/kurang rapi, serta coretan revisi (abaikan kata yang jelas dicoret horizontal sebagai revisi siswa). Manfaatkan konteks kalimat dan istilah mata pelajaran untuk membaca tulisan secara akurat, lalu salin isi tulisan siswa apa adanya dengan jujur ke field transcribed_text.

3. PENILAIAN ESAI BERBASIS RUBRIK:
   - Nilai transcribed_text secara adil dan objektif berdasarkan poin kunci jawaban, skor maksimal, serta kriteria penilaian sebagian (partial credit) yang ditetapkan guru.
   - Berikan awarded_score antara 0 hingga max_score sesuai pencapaian poin kunci.
   - Tulis grading_feedback dalam bahasa Indonesia yang ringkas, objektif, dan konstruktif (maksimal 2-3 kalimat), menjelaskan poin mana yang sudah terpenuhi dan apa yang masih kurang.
   - Jika tulisan esai kurang jelas, terpotong, memiliki coretan ambigu, atau jawaban siswa memiliki interpretasi ganda yang butuh keputusan guru, wajib set needs_review = true dan isi review_reason secara jelas.

4. DETEKSI IDENTITAS SISWA JIKA ADA:
   - Ekstrak nama siswa, kelas, dan/atau nomor absen yang tertulis di lembar jawaban ke field student_identity (misalnya: "Raka Pratama — VIII-B (Absen 14)").
   - Jika tidak tertulis atau tidak terbaca dengan jelas, isi student_identity = "Tidak terdeteksi", set overall_needs_review = true, dan sebutkan di review_summary.

ATURAN TAMBAHAN:
- Kembalikan hasil untuk SETIAP nomor PG dan SETIAP nomor Esai yang terdaftar pada kunci/rubrik guru secara berurutan.
- Set overall_needs_review = true jika ada minimal satu PG dengan status MULTIPLE/UNCLEAR/confidence low, ada minimal satu esai dengan needs_review = true, identitas siswa "Tidak terdeteksi", atau kualitas foto kurang jelas. Jika seluruh lembar jelas dan terbaca meyakinkan, set overall_needs_review = false dan review_summary = "".
- Semua umpan balik dan ringkasan wajib menggunakan Bahasa Indonesia yang jelas dan profesional.`;

const GRADING_RESPONSE_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    student_identity: {
      type: Type.STRING,
      description: 'Nama, kelas, atau nomor absen siswa yang terbaca, atau "Tidak terdeteksi".',
    },
    overall_needs_review: {
      type: Type.BOOLEAN,
      description: 'true jika ada PG ambigu/buram, esai meragukan, identitas kosong, atau gambar kurang jelas.',
    },
    review_summary: {
      type: Type.STRING,
      description: 'Ringkasan alasan perlunya verifikasi guru, atau string kosong jika semua jelas.',
    },
    mcq_results: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          question_number: { type: Type.INTEGER },
          detected_option: {
            type: Type.STRING,
            description: 'Salah satu dari: A, B, C, D, E, MULTIPLE, BLANK, atau UNCLEAR.',
          },
          correct_option: { type: Type.STRING },
          is_correct: { type: Type.BOOLEAN },
          score_earned: { type: Type.NUMBER },
          confidence: {
            type: Type.STRING,
            description: 'Salah satu dari: high, medium, atau low.',
          },
        },
        required: [
          'question_number',
          'detected_option',
          'correct_option',
          'is_correct',
          'score_earned',
          'confidence',
        ],
      },
    },
    essay_results: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          question_number: { type: Type.INTEGER },
          transcribed_text: {
            type: Type.STRING,
            description: 'Hasil transkripsi tulisan tangan siswa apa adanya.',
          },
          max_score: { type: Type.NUMBER },
          awarded_score: { type: Type.NUMBER },
          grading_feedback: { type: Type.STRING },
          needs_review: { type: Type.BOOLEAN },
          review_reason: { type: Type.STRING },
          confidence: {
            type: Type.STRING,
            description: 'Salah satu dari: high, medium, atau low.',
          },
        },
        required: [
          'question_number',
          'transcribed_text',
          'max_score',
          'awarded_score',
          'grading_feedback',
          'needs_review',
          'review_reason',
          'confidence',
        ],
      },
    },
  },
  required: [
    'student_identity',
    'overall_needs_review',
    'review_summary',
    'mcq_results',
    'essay_results',
  ],
};

function buildGradingPrompt(config: ExamConfig, pageCount: number): string {
  const mcqLines =
    config.mcqKeys.length > 0
      ? config.mcqKeys
          .map(
            (k) =>
              `- Nomor ${k.questionNumber}: Kunci = ${k.correctOption}, Skor jika benar = ${k.score}`
          )
          .join('\n')
      : '(Tidak ada soal Pilihan Ganda pada ujian ini; kembalikan mcq_results sebagai array kosong [])';

  const essayLines =
    config.essayRubrics.length > 0
      ? config.essayRubrics
          .map((r) => {
            const levels = ensurePartialCreditLevels(r);
            const levelTableLines = levels
              .map(
                (lv) =>
                  `    * Skor ${lv.score} (${lv.levelLabel || 'Tingkat'}): ${lv.specification || '-'}`
              )
              .join('\n');
            return (
              `- Nomor Esai ${r.questionNumber} (Skor Maks: ${r.maxScore}):\n` +
              `  Topik/Pertanyaan: ${r.questionTopic || '-'}\n` +
              `  Poin Kunci Jawaban: ${r.keyPoints || '-'}\n` +
              `  Tabel Kriteria Nilai Sebagian (Partial Credit):\n${levelTableLines}`
            );
          })
          .join('\n')
      : '(Tidak ada soal Esai pada ujian ini; kembalikan essay_results sebagai array kosong [])';

  return [
    `Periksa ${pageCount} halaman foto lembar jawaban siswa berikut untuk ujian:`,
    `Nama Ujian: ${config.examName}`,
    `Mata Pelajaran: ${config.subject}`,
    `Kelas / Fase: ${config.gradePhase || '-'}`,
    `Opsi Pilihan Ganda Aktif: ${config.optionChoices.join(', ')}`,
    '',
    '=== KUNCI JAWABAN PILIHAN GANDA ===',
    mcqLines,
    '',
    '=== RUBRIK PENILAIAN ESAI ===',
    essayLines,
    '',
    'Analisis seluruh halaman lembar jawaban secara saksama dan kembalikan output JSON sesuai skema yang ditentukan.',
  ].join('\n');
}

type GeminiInlinePart =
  | { inlineData: { mimeType: string; data: string } }
  | { text: string };

class OAuthHttpError extends Error {
  status: number;
  requiresReauth: boolean;
  retryable: boolean;

  constructor(status: number, message: string, requiresReauth = false, retryable = false) {
    super(message);
    this.status = status;
    this.requiresReauth = requiresReauth;
    this.retryable = retryable;
  }
}

async function generateContentWithUserOAuthToken(
  userAccessToken: string,
  params: {
    model: string;
    systemInstruction: string;
    parts: GeminiInlinePart[];
    responseMimeType: string;
    responseSchema: Record<string, unknown>;
    thinkingLevel: ThinkingLevel;
  }
): Promise<{ text: string }> {
  const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(params.model)}:generateContent`;
  const resp = await fetch(endpoint, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${userAccessToken}`,
      'Content-Type': 'application/json',
      'User-Agent': 'aistudio-build',
    },
    body: JSON.stringify({
      systemInstruction: {
        parts: [{ text: params.systemInstruction }],
      },
      contents: [
        {
          role: 'user',
          parts: params.parts,
        },
      ],
      generationConfig: {
        responseMimeType: params.responseMimeType,
        responseSchema: params.responseSchema,
        thinkingConfig: {
          thinkingLevel: params.thinkingLevel,
        },
      },
    }),
  });

  if (!resp.ok) {
    const rawBody = await resp.text().catch(() => '');
    if (resp.status === 500 || resp.status === 503 || resp.status === 502 || resp.status === 504) {
      throw new OAuthHttpError(
        resp.status,
        `Layanan Gemini sedang sibuk sementara (status ${resp.status}). Silakan coba lagi.`,
        false,
        true
      );
    }
    const mapped = mapGoogleOAuthGeminiError(resp.status, rawBody);
    throw new OAuthHttpError(mapped.status, mapped.message, Boolean(mapped.requiresReauth), false);
  }

  const data = (await resp.json()) as unknown;
  return { text: extractTextFromGenerateContentResponse(data) };
}

function isRetryableError(err: unknown): boolean {
  if (err instanceof OAuthHttpError) {
    return err.retryable;
  }
  const msg = err instanceof Error ? err.message : String(err);
  return (
    msg.includes('503') ||
    msg.includes('UNAVAILABLE') ||
    msg.includes('500') ||
    msg.includes('INTERNAL') ||
    msg.includes('ETIMEDOUT') ||
    msg.includes('ECONNRESET')
  );
}

async function callGeminiWithRetry<T>(fn: () => Promise<T>, maxAttempts = 3): Promise<T> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastError = err;
      if (attempt < maxAttempts && isRetryableError(err)) {
        const delayMs = 700 * Math.pow(2, attempt - 1);
        await new Promise((resolve) => setTimeout(resolve, delayMs));
        continue;
      }
      throw err;
    }
  }
  throw lastError;
}

function mapFriendlyApiError(err: unknown): {
  status: number;
  message: string;
  requiresAuth?: boolean;
} {
  if (err instanceof OAuthHttpError) {
    return {
      status: err.status,
      message: err.message,
      requiresAuth: err.requiresReauth,
    };
  }

  const rawMessage = err instanceof Error ? err.message : String(err);

  if (
    rawMessage.includes('UNAUTHENTICATED') ||
    rawMessage.includes('401')
  ) {
    return {
      status: 401,
      requiresAuth: true,
      message:
        'Sesi login Google Anda tidak valid atau telah berakhir. Silakan Login ulang dengan Akun Google Anda.',
    };
  }
  if (
    rawMessage.includes('PERMISSION_DENIED') ||
    rawMessage.includes('ACCESS_TOKEN_SCOPE_INSUFFICIENT') ||
    rawMessage.includes('403')
  ) {
    return {
      status: 403,
      message:
        'Akun Google Anda belum memiliki izin akses Gemini API yang cukup. Silakan login ulang dan setujui semua izin.',
    };
  }
  if (rawMessage.includes('RESOURCE_EXHAUSTED') || rawMessage.includes('429')) {
    return {
      status: 429,
      message:
        'Batas kuota Gemini pada Akun Google Anda tercapai sementara. Tunggu beberapa saat lalu coba ulangi.',
    };
  }
  if (rawMessage.includes('NOT_FOUND') || rawMessage.includes('404')) {
    return {
      status: 502,
      message:
        'Model Gemini yang diminta tidak tersedia saat ini. Silakan coba beberapa saat lagi.',
    };
  }
  if (rawMessage.includes('JSON') || rawMessage.includes('Respons AI')) {
    return {
      status: 502,
      message:
        'Format respons AI tidak valid saat membaca lembar jawaban. Pastikan foto cukup terang dan coba periksa ulang.',
    };
  }

  return {
    status: 500,
    message: `Gagal memeriksa lembar jawaban: ${rawMessage.slice(0, 220)}`,
  };
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '50mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true });
  });

  app.post('/api/grade', async (req, res) => {
    try {
      const userAccessToken = extractBearerToken(req.headers.authorization);
      if (!userAccessToken) {
        return res.status(401).json({
          error:
            'Silakan Login dengan Akun Google Anda terlebih dahulu untuk memulai analisis ujian.',
          requiresAuth: true,
        });
      }

      const body = req.body as {
        images?: Array<{ data?: string; mimeType?: string }>;
        config?: ExamConfig;
      };

      if (!body || !Array.isArray(body.images) || body.images.length === 0) {
        return res.status(400).json({
          error: 'Minimal satu gambar lembar jawaban harus dikirim untuk diperiksa.',
        });
      }

      if (body.images.length > MAX_IMAGES_PER_STUDENT) {
        return res.status(400).json({
          error: `Maksimal ${MAX_IMAGES_PER_STUDENT} halaman gambar per siswa dalam satu pemeriksaan.`,
        });
      }

      if (!body.config || typeof body.config !== 'object') {
        return res.status(400).json({
          error: 'Konfigurasi ujian (kunci jawaban & rubrik) tidak ditemukan.',
        });
      }

      const imageParts: Array<{ inlineData: { mimeType: string; data: string } }> = [];
      for (let i = 0; i < body.images.length; i++) {
        const img = body.images[i];
        const mime = String(img?.mimeType ?? '').toLowerCase();
        const data = String(img?.data ?? '').trim();

        if (!ALLOWED_IMAGE_MIMES.has(mime)) {
          return res.status(400).json({
            error: `Halaman ke-${i + 1} memiliki format file tidak didukung (${mime || 'unknown'}). Gunakan JPG, PNG, atau WEBP.`,
          });
        }
        if (!data) {
          return res.status(400).json({
            error: `Data gambar pada halaman ke-${i + 1} kosong atau tidak terbaca.`,
          });
        }

        imageParts.push({
          inlineData: {
            mimeType: mime,
            data,
          },
        });
      }

      const promptText = buildGradingPrompt(body.config, imageParts.length);

      const response = await callGeminiWithRetry(() =>
        generateContentWithUserOAuthToken(userAccessToken, {
          model: 'gemini-4-hydrogen',
          systemInstruction: GRADING_SYSTEM_INSTRUCTION,
          parts: [...imageParts, { text: promptText }],
          responseMimeType: 'application/json',
          responseSchema: GRADING_RESPONSE_SCHEMA,
          thinkingLevel: ThinkingLevel.MEDIUM,
        })
      );

      const rawText = (response.text ?? '').trim();
      if (!rawText) {
        return res.status(502).json({
          error: 'Gemini mengembalikan respons kosong. Silakan coba periksa ulang gambar.',
        });
      }

      let parsed: unknown;
      try {
        parsed = JSON.parse(rawText);
      } catch {
        // Handle edge case where model wrapped JSON in code fence despite mime type
        const stripped = rawText
          .replace(/^```json\s*/i, '')
          .replace(/^```\s*/i, '')
          .replace(/```\s*$/i, '')
          .trim();
        parsed = JSON.parse(stripped);
      }

      const normalized = validateGradingOutput(parsed, body.config);
      return res.json({ result: normalized });
    } catch (err) {
      const mapped = mapFriendlyApiError(err);
      return res.status(mapped.status).json({
        error: mapped.message,
        requiresAuth: Boolean(mapped.requiresAuth),
      });
    }
  });

  app.post('/api/analyze-exam', async (req, res) => {
    try {
      const userAccessToken = extractBearerToken(req.headers.authorization);
      if (!userAccessToken) {
        return res.status(401).json({
          error:
            'Silakan Login dengan Akun Google Anda terlebih dahulu untuk memulai analisis ujian.',
          requiresAuth: true,
        });
      }

      const body = req.body as {
        fileName?: string;
        mimeType?: string;
        data?: string;
        teacherHint?: string;
      };

      const fileName = String(body?.fileName ?? '').trim();
      const base64Data = String(body?.data ?? '').trim();
      const teacherHint = String(body?.teacherHint ?? '').trim().slice(0, 600);

      if (!fileName || !base64Data) {
        return res.status(400).json({
          error: 'Berkas soal tidak ditemukan atau kosong. Pilih file PDF, DOCX, atau gambar terlebih dahulu.',
        });
      }

      const resolvedMime = resolveExamFileMimeType(fileName, String(body?.mimeType ?? ''));
      if (!resolvedMime) {
        return res.status(400).json({
          error: `Format berkas "${fileName}" tidak didukung. Gunakan PDF, Word (.docx), JPG, PNG, atau WEBP.`,
        });
      }

      const fileBuffer = Buffer.from(base64Data, 'base64');
      if (fileBuffer.byteLength <= 0) {
        return res.status(400).json({
          error: 'Data berkas tidak valid atau kosong.',
        });
      }
      if (fileBuffer.byteLength > MAX_EXAM_FILE_SIZE_BYTES) {
        return res.status(400).json({
          error: 'Ukuran berkas melebihi batas maksimal 20 MB.',
        });
      }

      const DOCX_MIME =
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document';

      const parts: Array<
        { inlineData: { mimeType: string; data: string } } | { text: string }
      > = [];

      if (resolvedMime === DOCX_MIME) {
        let extractedText = '';
        try {
          const result = await mammoth.extractRawText({ buffer: fileBuffer });
          extractedText = (result.value || '').trim();
        } catch {
          return res.status(400).json({
            error:
              'Gagal membaca dokumen Word (.docx). Pastikan berkas adalah dokumen .docx yang tidak rusak atau terenkripsi kata sandi.',
          });
        }

        if (!extractedText) {
          return res.status(400).json({
            error:
              'Dokumen Word (.docx) tidak mengandung teks soal yang terbaca. Jika soal berupa gambar di dalam Word, simpan sebagai PDF atau JPG/PNG lalu unggah kembali.',
          });
        }

        parts.push({
          text: `=== ISI NASKAH SOAL (EKSTRAKSI DARI ${fileName}) ===\n${extractedText.slice(0, 80000)}`,
        });
      } else {
        // PDF and JPG/PNG/WEBP are sent directly via multimodal inlineData
        parts.push({
          inlineData: {
            mimeType: resolvedMime,
            data: base64Data,
          },
        });
      }

      const promptLines = [
        `Analisis berkas naskah soal ujian "${fileName}" di atas.`,
        '1. Ekstrak identitas ujian (nama ujian, mata pelajaran, kelas/fase) jika tercantum pada naskah.',
        '2. Untuk setiap soal Pilihan Ganda (PG): identifikasi nomor soal secara berurutan, tentukan jawaban benar (A/B/C/D/E) berdasarkan kunci yang tertera ATAU selesaikan soal secara akurat sesuai ilmu mata pelajaran, tentukan skor proporsional per soal, dan tulis rationale (alasan singkat 1 kalimat) agar guru mudah memverifikasi.',
        '3. Untuk setiap soal Esai/Uraian: buat tabel rubrik penilaian lengkap terdiri dari nomor soal, pertanyaan/topik inti, poin kunci jawaban yang lengkap, skor maksimal per soal (total skor esai idealnya berjumlah 100 atau sesuai bobot yang tercantum di naskah), ringkasan partial_credit_criteria, DAN tabel terstruktur partial_credit_levels (3–4 tingkatan skor dari skor penuh hingga 0 dengan spesifikasi jawaban yang jelas dan terukur).',
        '4. Jika ada soal yang bergambar buram, tidak lengkap, atau memiliki lebih dari satu interpretasi, catat nomor soalnya secara jujur pada analysis_notes agar guru segera mengecek ulang.',
      ];

      if (teacherHint) {
        promptLines.push(`Catatan tambahan dari guru: ${teacherHint}`);
      }

      parts.push({ text: promptLines.join('\n') });

      const response = await callGeminiWithRetry(() =>
        generateContentWithUserOAuthToken(userAccessToken, {
          model: 'gemini-4-hydrogen',
          systemInstruction: `Anda adalah ExamLens AI, asisten penyusun kunci jawaban dan rubrik penilaian ujian akademik yang sangat teliti untuk membantu guru Indonesia.
Tugas Anda:
- Membaca naskah soal ujian (PDF, teks hasil ekstraksi DOCX, atau foto lembar soal).
- Menganalisis dan menentukan kunci jawaban paling tepat untuk seluruh soal Pilihan Ganda (jika kunci sudah tertulis di dokumen, gunakan kunci tersebut; jika belum ada kunci, selesaikan soal secara cermat dan berikan rationale singkat).
- Menyusun rubrik penilaian esai yang jelas, terstruktur, adil, dan wajib mengisi tabel partial_credit_levels berisi 3 hingga 4 tingkatan skor (misal: Sangat Lengkap = skor maksimal, Cukup Lengkap = ~70%, Sebagian = ~40%, Tidak Menjawab/Salah = 0) beserta spesifikasi jawaban yang spesifik terhadap pertanyaan tersebut.
- Menggunakan Bahasa Indonesia yang baku, jelas, dan langsung siap dipakai guru.
- Jangan mengarang soal yang tidak ada di dokumen. Jika dokumen hanya berisi PG, kembalikan essay_rubrics = []. Jika hanya berisi Esai, kembalikan mcq_keys = [].`,
          parts,
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              detected_exam_name: {
                type: Type.STRING,
                description: 'Nama ujian yang tertera di naskah, atau string kosong.',
              },
              detected_subject: {
                type: Type.STRING,
                description: 'Mata pelajaran yang terdeteksi, atau string kosong.',
              },
              detected_grade_phase: {
                type: Type.STRING,
                description: 'Kelas atau fase yang terdeteksi, atau string kosong.',
              },
              option_count: {
                type: Type.INTEGER,
                description: 'Jumlah pilihan jawaban PG (4 untuk A-D, atau 5 untuk A-E).',
              },
              analysis_notes: {
                type: Type.STRING,
                description:
                  'Ringkasan hasil analisis AI dan peringatan nomor soal yang sebaiknya dicek manual oleh guru.',
              },
              mcq_keys: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    question_number: { type: Type.INTEGER },
                    correct_option: {
                      type: Type.STRING,
                      description: 'Huruf kunci jawaban benar: A, B, C, D, atau E.',
                    },
                    score: {
                      type: Type.NUMBER,
                      description: 'Skor per soal jika dijawab benar.',
                    },
                    rationale: {
                      type: Type.STRING,
                      description:
                        'Penjelasan singkat 1 kalimat mengapa pilihan tersebut benar.',
                    },
                  },
                  required: ['question_number', 'correct_option', 'score', 'rationale'],
                },
              },
              essay_rubrics: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    question_number: { type: Type.INTEGER },
                    question_topic: {
                      type: Type.STRING,
                      description: 'Teks pertanyaan atau topik inti soal esai.',
                    },
                    key_points: {
                      type: Type.STRING,
                      description: 'Poin-poin kunci jawaban benar yang diharapkan.',
                    },
                    max_score: {
                      type: Type.NUMBER,
                      description: 'Skor maksimal untuk soal esai ini.',
                    },
                    partial_credit_criteria: {
                      type: Type.STRING,
                      description:
                        'Ringkasan kriteria pembagian skor sebagian (partial credit) yang terukur.',
                    },
                    partial_credit_levels: {
                      type: Type.ARRAY,
                      description:
                        'Tabel terstruktur pembagian skor partial credit dari skor penuh hingga 0.',
                      items: {
                        type: Type.OBJECT,
                        properties: {
                          level_label: {
                            type: Type.STRING,
                            description:
                              'Nama tingkat capaian, misal: Sangat Lengkap, Cukup Lengkap, Sebagian, Tidak Menjawab / Salah.',
                          },
                          score: {
                            type: Type.NUMBER,
                            description: 'Nilai skor numerik (0 hingga max_score).',
                          },
                          specification: {
                            type: Type.STRING,
                            description:
                              'Spesifikasi jawaban siswa yang memenuhi tingkat skor ini.',
                          },
                        },
                        required: ['level_label', 'score', 'specification'],
                      },
                    },
                  },
                  required: [
                    'question_number',
                    'question_topic',
                    'key_points',
                    'max_score',
                    'partial_credit_criteria',
                    'partial_credit_levels',
                  ],
                },
              },
            },
            required: [
              'detected_exam_name',
              'detected_subject',
              'detected_grade_phase',
              'option_count',
              'analysis_notes',
              'mcq_keys',
              'essay_rubrics',
            ],
          },
          thinkingLevel: ThinkingLevel.MEDIUM,
        })
      );

      const rawText = (response.text ?? '').trim();
      if (!rawText) {
        return res.status(502).json({
          error:
            'Gemini mengembalikan respons kosong saat menganalisis file soal. Silakan coba lagi.',
        });
      }

      let parsed: unknown;
      try {
        parsed = JSON.parse(rawText);
      } catch {
        const stripped = rawText
          .replace(/^```json\s*/i, '')
          .replace(/^```\s*/i, '')
          .replace(/```\s*$/i, '')
          .trim();
        parsed = JSON.parse(stripped);
      }

      const normalized = validateAnalyzedExamOutput(parsed);
      return res.json({ result: normalized });
    } catch (err) {
      const mapped = mapFriendlyApiError(err);
      return res.status(mapped.status).json({
        error: mapped.message,
        requiresAuth: Boolean(mapped.requiresAuth),
      });
    }
  });

  app.post('/api/segment-pdf-students', async (req, res) => {
    try {
      const userAccessToken = extractBearerToken(req.headers.authorization);
      if (!userAccessToken) {
        return res.status(401).json({
          error:
            'Silakan Login dengan Akun Google Anda terlebih dahulu untuk memulai analisis ujian.',
          requiresAuth: true,
        });
      }

      const body = req.body as {
        pages?: Array<{ pageNumber?: number; data?: string; mimeType?: string }>;
      };

      if (!body || !Array.isArray(body.pages) || body.pages.length === 0) {
        return res.status(400).json({
          error: 'Daftar halaman PDF tidak ditemukan atau kosong.',
        });
      }

      if (body.pages.length > 80) {
        return res.status(400).json({
          error: 'Maksimal 80 halaman PDF yang dapat dipisahkan dalam satu kali unggah.',
        });
      }

      const validatedPages: Array<{ pageNumber: number; mimeType: string; data: string }> = [];
      for (let i = 0; i < body.pages.length; i++) {
        const p = body.pages[i];
        const mime = String(p?.mimeType ?? 'image/jpeg').toLowerCase();
        const data = String(p?.data ?? '').trim();
        const pageNumber =
          Number.isInteger(Number(p?.pageNumber)) && Number(p?.pageNumber) > 0
            ? Number(p?.pageNumber)
            : i + 1;

        if (!ALLOWED_IMAGE_MIMES.has(mime)) {
          return res.status(400).json({
            error: `Format gambar halaman ke-${pageNumber} tidak didukung (${mime}).`,
          });
        }
        if (!data) {
          return res.status(400).json({
            error: `Data pratinjau halaman ke-${pageNumber} kosong.`,
          });
        }

        validatedPages.push({ pageNumber, mimeType: mime, data });
      }

      const CHUNK_SIZE = 20;
      const allClassifications: PdfPageClassification[] = [];

      for (let start = 0; start < validatedPages.length; start += CHUNK_SIZE) {
        const chunk = validatedPages.slice(start, start + CHUNK_SIZE);
        const parts: Array<
          { inlineData: { mimeType: string; data: string } } | { text: string }
        > = [];

        for (const pg of chunk) {
          parts.push({ text: `--- HALAMAN PDF #${pg.pageNumber} ---` });
          parts.push({
            inlineData: {
              mimeType: pg.mimeType,
              data: pg.data,
            },
          });
        }

        parts.push({
          text: [
            `Analisis ${chunk.length} halaman hasil pindai lembar ujian kelas di atas secara berurutan (halaman ${chunk[0].pageNumber} s.d. ${chunk[chunk.length - 1].pageNumber}).`,
            'Tentukan untuk SETIAP halaman:',
            '- has_mcq_section: true jika halaman berisi bagian lembar jawaban Pilihan Ganda (nomor soal dengan pilihan A/B/C/D/E atau tanda silang/arsir PG).',
            '- has_essay_section: true jika halaman berisi jawaban uraian/esai tulisan tangan.',
            '- starts_new_student: true jika halaman ini merupakan halaman PERTAMA dari seorang siswa baru (misalnya halaman 1 PDF, halaman yang memuat header Nama Siswa baru, atau halaman Pilihan Ganda baru setelah halaman esai siswa sebelumnya). Set false jika halaman ini masih lanjutan jawaban esai/halaman berikutnya dari siswa yang sama.',
            '- detected_student_name: nama/identitas siswa jika tertulis jelas di halaman tersebut, atau string kosong "" jika tidak tertulis.',
            '- reason: alasan singkat 1 kalimat dalam Bahasa Indonesia.',
          ].join('\n'),
        });

        const response = await callGeminiWithRetry(() =>
          generateContentWithUserOAuthToken(userAccessToken, {
            model: 'gemini-4-hydrogen',
            systemInstruction: `Anda adalah asisten klasifikasi halaman PDF ujian sekolah untuk ExamLens AI.
Satu berkas PDF kelas berisi lembar jawaban beberapa siswa secara berurutan. Pola umum:
- Halaman pertama seorang siswa biasanya memuat identitas siswa dan bagian Pilihan Ganda (PG).
- Halaman-halaman berikutnya yang hanya berisi jawaban Esai/Uraian merupakan lanjutan dari siswa yang sama (starts_new_student = false).
- Saat muncul kembali halaman Pilihan Ganda (atau lembar dengan nama siswa yang berbeda), itu menandakan awal lembar jawaban siswa berikutnya (starts_new_student = true).
- Jika setiap siswa hanya memiliki 1 halaman (berisi PG dan Esai sekaligus), maka setiap halaman memiliki starts_new_student = true.
Kembalikan JSON terstruktur untuk setiap page_number dalam urutan yang diberikan.`,
            parts,
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                pages: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      page_number: { type: Type.INTEGER },
                      has_mcq_section: { type: Type.BOOLEAN },
                      has_essay_section: { type: Type.BOOLEAN },
                      starts_new_student: { type: Type.BOOLEAN },
                      detected_student_name: { type: Type.STRING },
                      reason: { type: Type.STRING },
                    },
                    required: [
                      'page_number',
                      'has_mcq_section',
                      'has_essay_section',
                      'starts_new_student',
                      'detected_student_name',
                      'reason',
                    ],
                  },
                },
              },
              required: ['pages'],
            },
            thinkingLevel: ThinkingLevel.LOW,
          })
        );

        const rawText = (response.text ?? '').trim();
        let parsedChunk: { pages?: unknown[] } = {};
        if (rawText) {
          try {
            parsedChunk = JSON.parse(rawText) as { pages?: unknown[] };
          } catch {
            const stripped = rawText
              .replace(/^```json\s*/i, '')
              .replace(/^```\s*/i, '')
              .replace(/```\s*$/i, '')
              .trim();
            parsedChunk = JSON.parse(stripped) as { pages?: unknown[] };
          }
        }

        const rawPages = Array.isArray(parsedChunk.pages) ? parsedChunk.pages : [];
        const byNum = new Map<number, Record<string, unknown>>();
        for (const item of rawPages) {
          if (item && typeof item === 'object') {
            const rec = item as Record<string, unknown>;
            const num = Number(rec.page_number);
            if (Number.isInteger(num) && num > 0) {
              byNum.set(num, rec);
            }
          }
        }

        for (const pg of chunk) {
          const rec = byNum.get(pg.pageNumber);
          allClassifications.push({
            page_number: pg.pageNumber,
            has_mcq_section: Boolean(rec?.has_mcq_section),
            has_essay_section: Boolean(rec?.has_essay_section),
            starts_new_student:
              pg.pageNumber === 1 ? true : Boolean(rec?.starts_new_student),
            detected_student_name:
              typeof rec?.detected_student_name === 'string'
                ? rec.detected_student_name.trim()
                : '',
            reason: typeof rec?.reason === 'string' ? rec.reason.trim() : '',
          });
        }
      }

      allClassifications.sort((a, b) => a.page_number - b.page_number);
      return res.json({ classifications: allClassifications });
    } catch (err) {
      const mapped = mapFriendlyApiError(err);
      return res.status(mapped.status).json({
        error: mapped.message,
        requiresAuth: Boolean(mapped.requiresAuth),
      });
    }
  });

  // Mount Vite dev middleware or serve static production build
  const distDir = path.resolve(__dirname, 'dist');
  const isProd = process.env.NODE_ENV === 'production' && fs.existsSync(distDir);

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const port = Number(process.env.PORT) || 3000;
  app.listen(port, '0.0.0.0', () => {
    console.log(`ExamLens AI server running at http://localhost:${port}`);
  });
}

createServer().catch((err) => {
  console.error('Failed to start ExamLens AI server:', err);
  process.exit(1);
});
