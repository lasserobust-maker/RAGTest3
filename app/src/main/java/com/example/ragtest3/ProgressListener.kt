package com.example.ragtest3

// ✅ SAM 지원되는 fun interface 로 선언해야 람다로 넘길 수 있어요
fun interface ProgressListener {
    fun onProgress(tokens: Int, elapsedMs: Long, speedTokPerSec: Double)
}