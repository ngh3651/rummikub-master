// Phone-only coach: an Android app that captures the official Rummikub app's screen,
// runs the repository's Python coach on the phone (Chaquopy) and draws the next move on top.
plugins {
    id("com.android.application") version "8.13.0" apply false
    id("org.jetbrains.kotlin.android") version "2.2.21" apply false
    id("com.chaquo.python") version "17.2.0" apply false
}
