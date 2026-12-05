"""Writes the demo PDFs and their labelled questions. These are explanatory notes, not real publications."""
import json
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate

OUT = Path(__file__).resolve().parents[1] / "data" / "sample"

PAPERS = {
    "attention.pdf": ("Notes on Attention and Transformers", [
        ("Abstract", "These notes explain how self-attention lets a model relate every token in a sequence to every other token. They cover scaling, multiple heads, position information and cost."),
        ("1 Introduction", "Recurrent networks read a sequence one step at a time, so information from early tokens must survive many updates before it can be used. This makes training hard to parallelise and weakens long-range dependencies. Self-attention removes the recurrence and compares all positions directly."),
        ("2 Scaled Dot-Product Attention", "Each token is projected into a query, a key and a value vector. The attention weight between two tokens is the softmax of the dot product of one query with the other key. The dot products are divided by the square root of the key dimension, because large values push the softmax into regions with very small gradients. The output for a token is the weighted sum of all value vectors."),
        ("3 Multiple Heads", "A single attention function averages over many kinds of relationship at once. Multi-head attention runs several attention functions in parallel on smaller projections, so that different heads can specialise in different relationships. The head outputs are concatenated and projected back to the model dimension."),
        ("4 Position Information", "Attention on its own is permutation invariant and cannot tell the first word from the last. Positional encodings are added to the token embeddings to restore word order. They may be fixed sinusoids or learned parameters."),
        ("5 Limitations", "The attention matrix has one entry for every pair of tokens, so memory and compute grow quadratically with sequence length. Sparse and linear attention variants reduce this cost by approximating the full matrix."),
    ]),
    "rag.pdf": ("Notes on Retrieval-Augmented Generation", [
        ("Abstract", "These notes describe retrieval-augmented generation, in which a language model is given passages fetched from an external collection before it answers."),
        ("1 Introduction", "A language model stores knowledge in its weights, which are frozen at training time and cannot cite where a claim came from. Retrieval-augmented generation supplies relevant passages at question time, so the knowledge base can be updated without retraining the model."),
        ("2 Chunking", "Documents are split into chunks before they are indexed. Chunks that are too large dilute the embedding with unrelated material, while chunks that are too small lose the context needed to interpret them. Semantic chunking places boundaries where the similarity between neighbouring sentences drops."),
        ("3 Hybrid Search", "Dense retrieval matches meaning but can miss rare identifiers such as gene names or error codes. Sparse retrieval with BM25 matches exact terms but misses paraphrases. Reciprocal rank fusion combines the two rankings using only each result's position, so their raw scores never need to be calibrated."),
        ("4 Reranking", "A cross-encoder reads the question and a passage together and predicts how relevant the passage is. This is more accurate than comparing two separate embeddings but too slow to run over a whole collection, so it is applied only to a short list of candidates."),
        ("5 Failure Modes", "A generator may ignore the retrieved passages and answer from memory. Requiring a citation for each claim makes unsupported statements easier to spot, although a citation does not prove that the passage actually supports the claim."),
    ]),
    "evaluation.pdf": ("Notes on Evaluating Retrieval", [
        ("Abstract", "These notes define common retrieval metrics and the care needed when building a test set."),
        ("1 Recall", "Recall at K is the fraction of all relevant items that appear in the top K results. It matters for retrieval-augmented generation because a passage that is never retrieved cannot be used by the generator."),
        ("2 Mean Reciprocal Rank", "The reciprocal rank of a query is one divided by the position of the first relevant result. Mean reciprocal rank averages this value over all queries. It rewards putting a correct passage near the top but ignores every relevant result after the first."),
        ("3 Graded Metrics", "Normalised discounted cumulative gain supports several levels of relevance and discounts results that appear lower in the list."),
        ("4 Building a Test Set", "Questions written while looking at a passage tend to reuse its words, which flatters keyword search. A better test set collects questions from real users or paraphrases them deliberately. Small test sets give noisy estimates, so differences of a few points should not be treated as meaningful."),
    ]),
    "class-imbalance.pdf": ("Notes on Class Imbalance in Machine Learning", [
        ("Abstract", "These notes cover what goes wrong when one class is far rarer than another and how to respond."),
        ("1 Misleading Accuracy", "When only one percent of examples are positive, a model that always predicts negative reaches ninety nine percent accuracy while detecting nothing. Precision, recall and the area under the precision-recall curve describe performance on the rare class far better."),
        ("2 Resampling", "Oversampling duplicates or synthesises minority examples, and undersampling discards majority examples. SMOTE synthesises new points by interpolating between a minority example and its nearest minority neighbours. Resampling must be applied only to the training split, otherwise information leaks into the test set and scores look better than they are."),
        ("3 Cost-Sensitive Learning", "Instead of changing the data, the loss function can assign a larger penalty to mistakes on the rare class. Focal loss reduces the weight of easy examples so that training concentrates on hard ones."),
        ("4 Threshold Selection", "A classifier's default threshold of one half is rarely optimal under imbalance. The threshold should be chosen on a validation set according to the relative cost of false positives and false negatives."),
    ]),
}

QUESTIONS = [
    ("Why are dot products scaled in attention?", "attention.pdf", "divided by the square root of the key dimension"),
    ("What is the benefit of using several attention heads?", "attention.pdf", "different heads can specialise in different relationships"),
    ("How does a transformer know the order of words?", "attention.pdf", "Positional encodings are added to the token embeddings"),
    ("Why is self-attention expensive for long inputs?", "attention.pdf", "grow quadratically with sequence length"),
    ("What problem do recurrent networks have with distant context?", "attention.pdf", "weakens long-range dependencies"),
    ("Can the knowledge base change without retraining?", "rag.pdf", "can be updated without retraining the model"),
    ("What goes wrong if passages are cut too big?", "rag.pdf", "dilute the embedding with unrelated material"),
    ("How are keyword and vector rankings merged?", "rag.pdf", "Reciprocal rank fusion combines the two rankings"),
    ("Why not run a cross-encoder on every document?", "rag.pdf", "too slow to run over a whole collection"),
    ("Does a citation guarantee a claim is true?", "rag.pdf", "a citation does not prove that the passage actually supports the claim"),
    ("How is MRR computed?", "evaluation.pdf", "one divided by the position of the first relevant result"),
    ("Why might a hand-written benchmark favour BM25?", "evaluation.pdf", "tend to reuse its words, which flatters keyword search"),
    ("Why is accuracy deceptive on rare events?", "class-imbalance.pdf", "a model that always predicts negative"),
    ("How does SMOTE create synthetic samples?", "class-imbalance.pdf", "interpolating between a minority example"),
    ("When should oversampling be applied to avoid leakage?", "class-imbalance.pdf", "applied only to the training split"),
    ("Which loss focuses training on difficult cases?", "class-imbalance.pdf", "Focal loss reduces the weight of easy examples"),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    for filename, (title, sections) in PAPERS.items():
        story = [Paragraph(title, styles["Title"]), Paragraph("Sample document written for the Marginalia demo.", styles["Italic"])]
        for heading, body in sections:
            story += [Paragraph(heading, styles["Heading2"]), Paragraph(body, styles["BodyText"])]
        SimpleDocTemplate(str(OUT / filename), pagesize=A4, title=title, invariant=1).build(story)
    items = [{"question": q, "document": d, "evidence": [e]} for q, d, e in QUESTIONS]
    (OUT / "eval_questions.json").write_text(json.dumps(items, indent=2))


if __name__ == "__main__":
    main()
