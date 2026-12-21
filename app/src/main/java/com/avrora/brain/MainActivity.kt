package com.avrora.brain

import android.app.Activity
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.ScrollView
import android.widget.TextView
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private lateinit var brain: Brain
    private lateinit var log: TextView
    private lateinit var scroll: ScrollView
    private lateinit var input: EditText
    // Один фоновый поток: ответы и обучение не мешают друг другу и не блокируют UI.
    private val worker = Executors.newSingleThreadExecutor()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        log = findViewById(R.id.log)
        scroll = findViewById(R.id.scroll)
        input = findViewById(R.id.input)

        brain = Brain(applicationContext)
        findViewById<Button>(R.id.send).setOnClickListener { send() }
        findViewById<Button>(R.id.train).setOnClickListener { train("Дообучение на истории...") }

        if (brain.net.steps == 0L) train("Первое обучение, подожди немного...")
    }

    private fun append(s: String) {
        log.append(s + "\n\n")
        scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
    }

    private fun send() {
        val text = input.text.toString().trim()
        if (text.isEmpty()) return
        input.setText("")
        append("Адонис: $text")
        worker.execute {
            val answer = brain.reply(text)
            runOnUiThread { append("Аврора: $answer") }
        }
    }

    private fun train(label: String) {
        append(label)
        worker.execute {
            val loss = brain.retrain()
            runOnUiThread { append("Готово. Ошибка модели: %.3f".format(loss)) }
        }
    }

    override fun onDestroy() {
        worker.shutdown()
        super.onDestroy()
    }
}
