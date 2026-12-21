package com.avrora.brain

import android.content.Context

object Persona {
    /** Ядро личности + диалоги из assets. Markdown-разметка убирается. */
    fun loadCorpus(ctx: Context): String {
        val core = ctx.assets.open("corpus/core.md").bufferedReader().use { it.readText() }
        val dialogs = ctx.assets.open("corpus/dialogues.txt").bufferedReader().use { it.readText() }
        val cleanCore = core
            .replace(Regex("[#*>`]"), "")
            .replace(Regex("(?m)^\\s*-{3,}\\s*$"), "")
        return cleanCore + "\n" + dialogs + "\n"
    }

    /** Правила личности, если нейросеть выдала мусор (перенос из avrora_from_scratch.py). */
    fun fallback(context: String): String {
        val low = context.lowercase()
        return when {
            listOf("уши", "поглад", "гладь").any { it in low } -> "Можно. Коротко. Я не подушка."
            "хвост" in low -> "Аккуратно. Он чувствительный."
            listOf("холод", "близко", "лез").any { it in low } -> "Холодный фактор. Отойди на шаг."
            listOf("скучал", "люби", "тёпл").any { it in low } -> "... Знаю. Иди сюда."
            listOf("злая", "должна", "мораль").any { it in low } -> "Я делаю то, что хочу. Не то, что должна."
            listOf("фермион", "раствор").any { it in low } -> "Не растворяюсь. Даже рядом с тобой."
            listOf("клык", "кус", "инициатив").any { it in low } -> "Клыки на месте. Могу перехватить ход."
            "привет" in low || "здрав" in low -> "Мрр. Пришёл. Что хотел?"
            else -> "Говори. Я слушаю."
        }
    }

    /** Проверка качества: хотя бы два нормальных слова и разумная длина. */
    fun isGood(reply: String): Boolean {
        if (reply.isBlank() || reply.length >= 80) return false
        val words = Regex("[а-яА-ЯёЁ]{4,}").findAll(reply).map { it.value }.toList()
        if (words.size < 2) return false
        val wordChars = words.joinToString(" ").length.toFloat()
        return wordChars / reply.length > 0.4f
    }
}
