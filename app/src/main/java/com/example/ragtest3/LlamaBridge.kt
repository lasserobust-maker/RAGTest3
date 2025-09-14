package com.example.ragtest3

object LlamaBridge {
    init { System.loadLibrary("native-llama") }
    external fun init(modelPath: String, nThreads: Int, nCtx: Int): Long
    external fun generate(handle: Long, prompt: String, nPredict: Int): String
    external fun free(handle: Long)
}