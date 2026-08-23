package com.onscreentl.mobile.data

import com.onscreentl.mobile.model.AppSettings
import com.onscreentl.mobile.model.TranslationProvider
import java.net.HttpURLConnection
import java.net.URI
import java.net.URLEncoder
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap
import org.json.JSONArray
import org.json.JSONObject

class TranslationClient {
    private val cache = ConcurrentHashMap<String, String>()

    fun translate(text: String, settings: AppSettings): String {
        val source = normalizeRecognizedText(text)
        if (source.isEmpty()) return ""
        val cacheKey = digest(
            listOf(
                settings.provider.name,
                settings.sourceLanguage.name,
                settings.targetLanguage.name,
                source,
            ).joinToString("\u0000"),
        )
        return cache[cacheKey] ?: when (settings.provider) {
            TranslationProvider.GOOGLE -> translateGoogle(source, settings)
            TranslationProvider.DEEPL -> translateDeepL(source, settings)
        }.trim().also { cache[cacheKey] = it }
    }

    private fun translateGoogle(text: String, settings: AppSettings): String {
        val query = formEncode(
            mapOf(
                "client" to "gtx",
                "sl" to settings.sourceLanguage.translationCode,
                "tl" to settings.targetLanguage.translationCode,
                "dt" to "t",
                "q" to text,
            ),
        )
        val connection = open("https://translate.googleapis.com/translate_a/single?$query")
        return connection.useResponse { body ->
            val segments = JSONArray(body).getJSONArray(0)
            buildString {
                for (index in 0 until segments.length()) {
                    val value = segments.optJSONArray(index)?.optString(0).orEmpty()
                    append(value)
                }
            }
        }
    }

    private fun translateDeepL(text: String, settings: AppSettings): String {
        val apiKey = settings.deeplApiKey.trim()
        require(apiKey.isNotEmpty()) { "Enter a DeepL API key before starting." }
        val body = formEncode(
            mapOf(
                "text" to text,
                "source_lang" to if (settings.sourceLanguage.usesJapaneseRecognizer) "JA" else "ZH",
                "target_lang" to settings.targetLanguage.deeplCode,
            ),
        ).toByteArray(StandardCharsets.UTF_8)
        val connection = open("https://api-free.deepl.com/v2/translate").apply {
            requestMethod = "POST"
            doOutput = true
            setRequestProperty("Authorization", "DeepL-Auth-Key $apiKey")
            setRequestProperty("Content-Type", "application/x-www-form-urlencoded")
            outputStream.use { it.write(body) }
        }
        return connection.useResponse { response ->
            JSONObject(response)
                .getJSONArray("translations")
                .getJSONObject(0)
                .getString("text")
        }
    }

    private fun open(url: String): HttpURLConnection =
        (URI(url).toURL().openConnection() as HttpURLConnection).apply {
            connectTimeout = 12_000
            readTimeout = 12_000
            setRequestProperty("User-Agent", "OnScreenTL-Android/0.1")
        }

    private inline fun <T> HttpURLConnection.useResponse(block: (String) -> T): T = try {
        val stream = if (responseCode in 200..299) inputStream else errorStream
        val body = stream?.bufferedReader(StandardCharsets.UTF_8)?.use { it.readText() }.orEmpty()
        if (responseCode !in 200..299) {
            error("Translation service returned HTTP $responseCode: ${body.take(160)}")
        }
        block(body)
    } finally {
        disconnect()
    }

    private fun formEncode(values: Map<String, String>): String = values.entries.joinToString("&") {
        "${urlEncode(it.key)}=${urlEncode(it.value)}"
    }

    private fun urlEncode(value: String): String =
        URLEncoder.encode(value, StandardCharsets.UTF_8.name())

    private fun digest(value: String): String = MessageDigest.getInstance("SHA-256")
        .digest(value.toByteArray(StandardCharsets.UTF_8))
        .joinToString("") { "%02x".format(it) }
}

fun containsCjk(text: String): Boolean = text.any { character ->
    character in '\u3040'..'\u30ff' ||
        character in '\u3400'..'\u4dbf' ||
        character in '\u4e00'..'\u9fff' ||
        character in '\uf900'..'\ufaff'
}

fun normalizeRecognizedText(text: String): String = text
    .lineSequence()
    .map(String::trim)
    .filter(String::isNotEmpty)
    .joinToString("\n")
    .trim()
