import os

# Bot configuration
BOT_TOKEN = os.getenv("BOT_TOKEN",
                      "8283369012:AAE0sHgzUCwRmWmlSCsE8Nk0Xs-Nml1qq_A")
# Fix channel ID - this might be causing the "chat not found" error
# You need to replace this with your actual channel ID
CHANNEL_ID = -1002970823092  # Make sure this is your correct channel ID
CHANNEL_LINK = "https://t.me/+Wk0o0EGVFps4ZjBk"

# Local AI configuration
LOCAL_MODEL_PATH = "bilalRahib/TinyLLama-NSFW-Chatbot"
MAX_NEW_TOKENS = 60
TEMPERATURE = 0.8

# Chat configuration
FREE_MESSAGES_LIMIT = 2
CREDITS_PER_MESSAGE = 2

# Messages in Italian
MESSAGES = {
    "not_subscribed": "❎ Per utilizzare il bot unisciti a questi canali:",
    "welcome": "Utente Anonimo, benvenuto nel bot",
    "checking": "Controllo iscrizione...",
    "error": "Si è verificato un errore. Riprova più tardi."
}

# Button labels
BUTTONS = {
    "channel": "1️⃣ Canale",
    "refresh": "♻️ Aggiorna",
    "new_chat": "✅ Nuova Chat",
    "profile": "👤 Profilo",
    "buy_credits": "🪙 Compra crediti"
}
