cmake_minimum_required(VERSION 3.22)
project(native-llama C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 1) ggml Vulkan 백엔드 ON
set(GGML_VULKAN ON CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)

if(ANDROID)
    include_directories(BEFORE SYSTEM
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    )
endif()

# 2) llama.cpp 추가 (경로 유지)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp)

# 3) 앱 네이티브 so
add_library(native-llama SHARED
    native-llama.cpp
)

# 4) Vulkan 링크 분기: ANDROID는 'vulkan'로, 그 외는 패키지
if(ANDROID)
    if(DEFINED ENV{VULKAN_SDK})
        message(STATUS "VULKAN_SDK = $ENV{VULKAN_SDK}")
        # 이 include_directories는 상위 디렉터리에서 설정하면
        # add_subdirectory(llama.cpp) 아래(ggml-vulkan)까지 전파됩니다.
        include_directories(BEFORE SYSTEM "$ENV{VULKAN_SDK}/Include")
    else()
        message(FATAL_ERROR "VULKAN_SDK 환경변수가 없습니다. Vulkan SDK를 설치하세요.")
    endif()
endif()

target_link_libraries(native-llama
    PRIVATE
    llama
    ${VULKAN_LIB}
    log
    android
)

# (선택) 최적화
target_compile_options(native-llama PRIVATE -O3 -DNDEBUG)
