plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val serverBaseUrl = providers.gradleProperty("serverBaseUrl")
    .orElse(providers.environmentVariable("SHOPPING_SERVER_BASE_URL"))
    .orElse("https://api.example.com")

android {
    buildFeatures {
        buildConfig = true
    }

    namespace = "com.example.ragshoppingagent"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.example.ragshoppingagent"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
        val configuredUrl = serverBaseUrl.get().trimEnd('/')
            .replace("\\", "\\\\").replace("\"", "\\\"")
        buildConfigField("String", "SERVER_BASE_URL", "\"$configuredUrl\"")
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_1_8
        targetCompatibility = JavaVersion.VERSION_1_8
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_1_8)
    }
}
