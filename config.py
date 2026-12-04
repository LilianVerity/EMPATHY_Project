"""Shared settings: emotions, response strategies, cost matrix, paths."""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("MELD_DATA_DIR", os.path.join(HERE, "data"))

# Which features to use:
#   "classic" = MELD's pre-extracted GloVe (text) + openSMILE (audio)   [v1-v3]
#   "modern"  = RoBERTa (text) + wav2vec2 (audio), made by modern/extract_features.py   [v4]
FEATURES = os.environ.get("MELD_FEATURES", "classic")
MODERN_DIR = os.environ.get("MELD_MODERN_DIR", "/content/drive/MyDrive/empathy_modern_features")
RESULTS_DIR = os.environ.get("MELD_RESULTS_DIR",
                             os.path.join(HERE, "results" if FEATURES == "classic" else "results_modern"))

EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
E2I = {e: i for i, e in enumerate(EMOTIONS)}

# Emotion -> empathic response strategy
STRATEGY = {
    "anger":    "Validate",      # Reflection of Feelings (Liu et al., 2021)
    "disgust":  "Acknowledge",   # Restatement or Paraphrasing (Liu et al., 2021)
    "fear":     "Reassure",      # Affirmation and Reassurance (Liu et al., 2021)
    "joy":      "Celebrate",     # positive affect (Rashkin et al., 2019)
    "neutral":  "Inform",        # Information (Liu et al., 2021)
    "sadness":  "Comfort",       # Reflection of Feelings (Liu et al., 2021)
    "surprise": "Clarify",       # Question (Liu et al., 2021)
}

# Cost matrix: rows = TRUE emotion, cols = PREDICTED emotion (order = EMOTIONS)
# 0 = correct, 1 = mild, 2 = moderate, 3 = severe
COST = np.array([
    #  ang dis fea joy neu sad sur
    [  0,  1,  1,  3,  2,  1,  1],  # anger
    [  1,  0,  1,  3,  2,  1,  1],  # disgust
    [  1,  1,  0,  3,  2,  1,  1],  # fear
    [  2,  2,  2,  0,  1,  2,  1],  # joy
    [  1,  1,  1,  1,  0,  1,  1],  # neutral
    [  1,  1,  1,  3,  2,  0,  1],  # sadness
    [  1,  1,  1,  2,  1,  1,  0],  # surprise
])
BINARY_COST = 1 - np.eye(len(EMOTIONS), dtype=int)   # robustness: any error = 1
FLAT_COST = np.minimum(COST, 2)                      # robustness: severe treated as moderate
IRR_THRESHOLD = 2                                    # cost >= 2 counts as an inappropriate response

# Feature files inside MELD.Features.Models.tar.gz
TEXT_PKL_NAME = "text_glove_average_emotion.pkl"                 # 300-d GloVe average
AUDIO_PKL_NAME = "audio_embeddings_feature_selection_emotion.pkl"  # 1611-d openSMILE
CSV_NAMES = {"train": "train_sent_emo.csv", "dev": "dev_sent_emo.csv", "test": "test_sent_emo.csv"}

# Classifier settings (same head for both conditions)
HEAD = "logreg"            # "logreg" (fast, deterministic) or "mlp" (1 hidden layer)
SEEDS_MLP = [0, 1, 2, 3, 4]
GRID_LOGREG = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1e-1]   # C values, chosen on dev macro-F1
GRID_MLP = [1e-4, 1e-3, 1e-2, 1e-1]      # alpha values

# Audio has 1611 dims vs 300 for text; compress it with PCA (fit on train only) so it
# does not swamp the text features in early fusion. Set to None to use all 1611 dims.
AUDIO_PCA_DIM = 100 if FEATURES == "classic" else None   # modern: text and audio are both 768-d
INCLUDE_AUDIO_ONLY = True   # also train an audio-only model (diagnostic, reported in main table)

# "Ask when unsure": if the model's top confidence is below a threshold, choose Clarify
# (ask a question) instead of guessing. The threshold is tuned on the DEV set.
CLARIFY_EMOTION = "surprise"                       # the emotion whose strategy is Clarify
ASK_THRESHOLDS = [round(t, 2) for t in np.arange(0.10, 0.91, 0.01)]
MAX_CLARIFY = 0.25   # a system that asks questions all the time is annoying: Clarify on at most 1 in 4 lines
                     # (the threshold is the one with the fewest inappropriate responses on dev within this limit)

# Group-rated cost matrix (made by cost_agreement.py from your groupmates' ratings).
# If this file exists, run_experiment.py also reports results with it.
GROUP_COST_FILE = os.path.join(HERE, "cost_matrix_group.csv")
SHORT_LINE_WORDS = 2       # lines with <= this many words count as "very short"
