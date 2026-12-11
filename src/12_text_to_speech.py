
import pyttsx3

def speak_text(text):
    """
    Convert English text into speech offline using pyttsx3.
    """

    if not text or not text.strip():
        print("No text available for speech.")
        return

    try:
        engine = pyttsx3.init()

        # Speech settings
        engine.setProperty("rate", 150)
        engine.setProperty("volume", 1.0)

        # Speak corrected English text
        engine.say(text)
        engine.runAndWait()

        engine.stop()

        print("Text-to-Speech completed successfully!")

    except Exception as error:
        print("TTS error:", error)

if __name__ == "__main__":

    print("=" * 40)
    print("OFFLINE ISL TEXT-TO-SPEECH TEST")
    print("=" * 40)

    sample_text = input("\nEnter text to speak: ")

    speak_text(sample_text)