package com.avrora.brain

import android.content.Context
import java.io.File

/** Всё, что связано с моделью и историей: ответ, онлайн-обучение, полное дообучение. */
class Brain(app: Context) {
    private val vocab = CharVocab()
    private val netFile = File(app.filesDir, "net.bin")
    private val histFile = File(app.filesDir, "history.txt")
    private val corpus: String = Persona.loadCorpus(app)
    val net: CharNet = CharNet.load(netFile, vocab) ?: CharNet(vocab)

    @Synchronized
    fun reply(user: String): String {
        val recent = if (histFile.exists()) histFile.readText().takeLast(400) else ""
        var answer = net.generate(recent + "Адонис: $user\nАврора: ")
        if (!Persona.isGood(answer)) answer = Persona.fallback(recent + user)

        val turn = "Адонис: $user\nАврора: $answer\n"
        histFile.appendText(turn)
        // Онлайн-обучение: модель подстраивается под каждый новый обмен репликами.
        net.trainOn(turn, epochs = 2, lr = 0.02f)
        net.save(netFile)
        return answer
    }

    /** Полное дообучение на корпусе + всей истории. Может занять время на телефоне. */
    @Synchronized
    fun retrain(): Float {
        val hist = if (histFile.exists()) histFile.readText() else ""
        val loss = net.trainOn(corpus + hist, epochs = 2, lr = 0.05f)
        net.save(netFile)
        return loss
    }
}
