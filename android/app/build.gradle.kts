import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("com.chaquo.python")
}

// The repository root (this project lives in <repo>/android).
val repoRoot: File = rootProject.projectDir.parentFile

// CI sets GITHUB_RUN_NUMBER, so every build from main installs over the previous one.
val buildNumber: Int = System.getenv("GITHUB_RUN_NUMBER")?.toIntOrNull() ?: 1

android {
    namespace = "io.github.ngh3651.rummikubcoach"
    compileSdk = 36

    defaultConfig {
        applicationId = "io.github.ngh3651.rummikubcoach"
        minSdk = 26
        targetSdk = 35
        versionCode = buildNumber
        versionName = "0.1.$buildNumber"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        // files the instrumented tests write with TestStorage are pulled into
        // build/outputs/connected_android_test_additional_output
        testInstrumentationRunnerArguments["useTestStorageService"] = "true"
        ndk {
            // phones (arm64) and the x86_64 emulator used by CI
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
    }

    signingConfigs {
        // A fixed key checked into the repository (not a secret: it only signs test builds),
        // so every CI build has the same signature and installs over the previous one.
        getByName("debug") {
            storeFile = file("debug.keystore")
            storePassword = "android"
            keyAlias = "androiddebugkey"
            keyPassword = "android"
        }
    }

    buildTypes {
        getByName("debug") {
            signingConfig = signingConfigs.getByName("debug")
        }
        getByName("release") {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
    }

    lint {
        abortOnError = false
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

// ------------------------------------------------------------------ Python (Chaquopy)
// The coach itself is the repository's Python package `rummikub` (src/rummikub). Its data
// files (value-net weights, screen profile, glyph templates) are copied into a small package
// `rummikub_assets`; Chaquopy extracts a package's data files when it is first imported.
val pythonAssetsRoot: File = layout.buildDirectory.dir("generated/python-assets").get().asFile

val syncPythonAssets by tasks.registering(Sync::class) {
    description = "Copies models/ and profiles/ into the rummikub_assets Python package."
    into(pythonAssetsRoot)
    into("rummikub_assets") {
        from("python-assets") { include("__init__.py") }
        into("models") {
            from(File(repoRoot, "models")) { include("*.npz", "*.json") }
        }
        into("profiles") {
            from(File(repoRoot, "profiles")) { include("*.json", "*.npz") }
        }
    }
}

tasks.named("preBuild") { dependsOn(syncPythonAssets) }
tasks.configureEach {
    // every Chaquopy task that reads the Python source directories
    if (name != "syncPythonAssets" && name.contains("Python")) dependsOn(syncPythonAssets)
}

chaquopy {
    defaultConfig {
        version = "3.13"
        pip {
            // the phone path of the coach needs NumPy only (no SciPy / Pillow)
            install("numpy==1.26.2")
        }
        // the coach opens the model / profile files by path: keep them as real files on the phone
        extractPackages("rummikub_assets")
    }
    sourceSets {
        getByName("main") {
            srcDir(File(repoRoot, "src"))
            srcDir(pythonAssetsRoot)
        }
    }
}

dependencies {
    testImplementation("junit:junit:4.13.2")
    // the real org.json for JVM unit tests (android.jar only has stubs)
    testImplementation("org.json:json:20250517")

    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test:core:1.6.1")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test.services:storage:1.5.0")
    androidTestUtil("androidx.test.services:test-services:1.5.0")
}
