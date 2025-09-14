package com.example.ragtest3

object NativeLlama {
    init { System.loadLibrary("native-llama") }  // CMake의 add_library(native-llama ...)와 동일해야 함
    external fun init(modelPath: String, nCtx: Int, nThreads: Int): Long
    external fun generate(handle: Long, prompt: String, nPredict: Int): String
    external fun free(handle: Long)
    @JvmStatic external fun setProgressListener(listener: ProgressListener?)
}