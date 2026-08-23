package com.onscreentl.mobile.service

enum class TranslationPhase {
    IDLE,
    STARTING,
    SCANNING,
    PAUSED,
    ERROR,
}

data class TranslationStatus(
    val phase: TranslationPhase = TranslationPhase.IDLE,
    val message: String = "Ready to translate",
) {
    val isRunning: Boolean
        get() = phase == TranslationPhase.STARTING ||
            phase == TranslationPhase.SCANNING ||
            phase == TranslationPhase.PAUSED ||
            phase == TranslationPhase.ERROR
}

object TranslationRuntime {
    @Volatile
    var status = TranslationStatus()
        private set

    fun update(phase: TranslationPhase, message: String) {
        status = TranslationStatus(phase, message)
    }
}
