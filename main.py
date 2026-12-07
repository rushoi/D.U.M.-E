from sentence_transformers import SentenceTransformer
import torch
import opener

# 1. Load the model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 2. Define your intents and 3–5 example phrases for each
intent_examples = {
    "track_order": [
        "Where is my package?",
        "Track my order status",
        "When will my delivery arrive?",
    ],
    "cancel_subscription": [
        "I want to cancel my plan",
        "Stop charging my card",
        "Close my account and end membership",
    ],
    "reset_password": [
        "I forgot my password",
        "How do I log back into my account?",
        "Send me a password reset link",
    ],
    "git_commit":["Commit all current changes to the repository with an appropriate commit message.",
                    "Review the modified files, stage all relevant changes, and commit the current project.",
                    "Create a Git commit summarizing the latest implementation. Use a concise, descriptive commit message.",
                "Check the working tree, identify all uncommitted changes, and commit them without modifying the existing code.",
    "Commit the current project state using conventional commit message formatting. Do not include generated files or sensitive information."],

    "open_explorer":["Open File Explorer.","Launch the file manager.",
                     "Open my PC's file browser.",
                     "Show me the folders on my computer.",
                     "Bring up Windows Explorer.]",]
}

# 3. Pre-encode all example phrases once so live detection is instant
intent_labels = []
example_phrases = []
for intent, phrases in intent_examples.items():
    for phrase in phrases:
        intent_labels.append(intent)
        example_phrases.append(phrase)

example_embeddings = model.encode(example_phrases)

# 4. Match a new user message against your intent examples
def detect_intent(user_message, threshold=0.45):
    query_embedding = model.encode(user_message)
    scores = model.similarity(query_embedding, example_embeddings)[0]

    best_idx = int(torch.argmax(scores))
    best_score = float(scores[best_idx])

    # Reject messages that don't closely match any known intent
    if best_score < threshold:
        return "unknown_intent", best_score

    return intent_labels[best_idx], best_score


query = "can you open all the files"
intent, confidence = detect_intent(query)
print(f"Query: '{query}'\n  -> Intent: {intent} (score: {confidence:.4f})\n")
if intent == "open_explorer":
    opener.code()