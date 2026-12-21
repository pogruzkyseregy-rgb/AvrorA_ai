package com.avrora.brain

import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.PI
import kotlin.math.pow
import kotlin.math.sqrt
import kotlin.math.tanh
import kotlin.random.Random

/** Символьный словарь с фиксированным алфавитом, чтобы веса не ломались при обновлении корпуса. */
class CharVocab {
    private val chars: List<Char> = CHARSET.toList()
    private val index: Map<Char, Int> = chars.withIndex().associate { it.value to it.index }
    val size = chars.size
    val space = index[' ']!!
    val newline = index['\n']!!

    fun encode(s: String): IntArray = IntArray(s.length) { index[s[it]] ?: space }
    fun char(i: Int): Char = chars[i]

    companion object {
        private const val LOWER = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
        val CHARSET: String = (LOWER + LOWER.uppercase() +
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?-:;()\"'«»…—\n")
            .toList().distinct().joinToString("")
    }
}

/**
 * Маленькая нейросеть на чистом Kotlin (без внешних библиотек):
 * последние [ctx] символов -> эмбеддинги -> tanh-слой -> softmax по символам.
 * Обучение: SGD с ручным backprop, поэтому работает на телефоне.
 */
class CharNet(
    private val vocab: CharVocab,
    val ctx: Int = 40,
    val embDim: Int = 16,
    val hidden: Int = 192,
) {
    private val V = vocab.size
    private val D = ctx * embDim
    private val rnd = Random(1234)

    val emb = FloatArray(V * embDim) { gauss() * 0.1f }
    val w1 = FloatArray(hidden * D) { gauss() * sqrt(1f / D) }
    val b1 = FloatArray(hidden)
    val w2 = FloatArray(V * hidden) { gauss() * sqrt(1f / hidden) }
    val b2 = FloatArray(V)
    var steps = 0L

    private fun gauss(): Float {
        val u1 = rnd.nextFloat().coerceAtLeast(1e-7f)
        val u2 = rnd.nextFloat()
        return sqrt(-2f * ln(u1)) * cos(2f * PI.toFloat() * u2)
    }

    private fun forward(ids: IntArray, x: FloatArray, h: FloatArray, p: FloatArray) {
        for (i in 0 until ctx) System.arraycopy(emb, ids[i] * embDim, x, i * embDim, embDim)
        for (j in 0 until hidden) {
            var s = b1[j]
            val off = j * D
            for (d in 0 until D) s += w1[off + d] * x[d]
            h[j] = tanh(s)
        }
        var max = -Float.MAX_VALUE
        for (v in 0 until V) {
            var s = b2[v]
            val off = v * hidden
            for (j in 0 until hidden) s += w2[off + j] * h[j]
            p[v] = s
            if (s > max) max = s
        }
        var sum = 0f
        for (v in 0 until V) {
            p[v] = exp(p[v] - max)
            sum += p[v]
        }
        for (v in 0 until V) p[v] /= sum
    }

    /** Один шаг обучения на окне [ids] -> [target]. Возвращает loss. */
    private fun trainStep(ids: IntArray, target: Int, lr: Float): Float {
        val x = FloatArray(D)
        val h = FloatArray(hidden)
        val p = FloatArray(V)
        forward(ids, x, h, p)
        val loss = -ln(p[target].coerceAtLeast(1e-9f))
        p[target] -= 1f // градиент по логитам

        val dh = FloatArray(hidden)
        for (v in 0 until V) {
            val g = p[v]
            val off = v * hidden
            for (j in 0 until hidden) {
                dh[j] += w2[off + j] * g
                w2[off + j] -= lr * g * h[j]
            }
            b2[v] -= lr * g
        }

        val dx = FloatArray(D)
        for (j in 0 until hidden) {
            val g = dh[j] * (1f - h[j] * h[j])
            val off = j * D
            for (d in 0 until D) {
                dx[d] += w1[off + d] * g
                w1[off + d] -= lr * g * x[d]
            }
            b1[j] -= lr * g
        }

        for (i in 0 until ctx) {
            val base = ids[i] * embDim
            for (e in 0 until embDim) emb[base + e] -= lr * dx[i * embDim + e]
        }
        steps++
        return loss
    }

    /** Проходит по тексту скользящим окном. Возвращает средний loss. */
    fun trainOn(text: String, epochs: Int, lr: Float, progress: (Float) -> Unit = {}): Float {
        val ids = vocab.encode(text)
        val n = ids.size - ctx
        if (n <= 0) return 0f
        var sum = 0.0
        var count = 0
        for (e in 0 until epochs) {
            for (pos in 0 until n) {
                sum += trainStep(ids.copyOfRange(pos, pos + ctx), ids[pos + ctx], lr)
                count++
            }
            progress((e + 1).toFloat() / epochs)
        }
        return (sum / count).toFloat()
    }

    /** Генерация по символам до перевода строки. */
    fun generate(prompt: String, maxLen: Int = 100, temperature: Float = 0.7f): String {
        val hist = vocab.encode(prompt).toMutableList()
        while (hist.size < ctx) hist.add(0, vocab.space)
        val x = FloatArray(D)
        val h = FloatArray(hidden)
        val p = FloatArray(V)
        val out = StringBuilder()
        for (step in 0 until maxLen) {
            val win = IntArray(ctx) { hist[hist.size - ctx + it] }
            forward(win, x, h, p)
            val q = DoubleArray(V) { p[it].toDouble().pow(1.0 / temperature) }
            var r = rnd.nextDouble() * q.sum()
            var pick = V - 1
            for (v in 0 until V) {
                r -= q[v]
                if (r <= 0) { pick = v; break }
            }
            if (pick == vocab.newline) break
            out.append(vocab.char(pick))
            hist.add(pick)
        }
        return out.toString().trim()
    }

    fun save(file: File) {
        DataOutputStream(BufferedOutputStream(FileOutputStream(file))).use { o ->
            o.writeInt(MAGIC); o.writeInt(V); o.writeInt(ctx); o.writeInt(embDim); o.writeInt(hidden)
            o.writeLong(steps)
            for (arr in listOf(emb, w1, b1, w2, b2)) for (f in arr) o.writeFloat(f)
        }
    }

    companion object {
        private const val MAGIC = 0xA7012

        fun load(file: File, vocab: CharVocab): CharNet? {
            if (!file.exists()) return null
            return try {
                DataInputStream(BufferedInputStream(FileInputStream(file))).use { i ->
                    if (i.readInt() != MAGIC) return null
                    val v = i.readInt()
                    val c = i.readInt()
                    val e = i.readInt()
                    val hid = i.readInt()
                    if (v != vocab.size) return null
                    val net = CharNet(vocab, c, e, hid)
                    net.steps = i.readLong()
                    for (arr in listOf(net.emb, net.w1, net.b1, net.w2, net.b2)) {
                        for (k in arr.indices) arr[k] = i.readFloat()
                    }
                    net
                }
            } catch (ex: Exception) {
                null
            }
        }
    }
}
