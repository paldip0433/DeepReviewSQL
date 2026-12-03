
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS reviews (
    review_id INTEGER PRIMARY KEY,
    rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    text TEXT NOT NULL,
    sentiment TEXT NOT NULL
        CHECK (sentiment IN ('Negative', 'Neutral', 'Positive')),
    sentiment_id INTEGER NOT NULL
        CHECK (sentiment_id BETWEEN 0 AND 2),
    word_count INTEGER NOT NULL CHECK (word_count >= 0),
    char_count INTEGER NOT NULL CHECK (char_count >= 0),
    is_positive INTEGER NOT NULL CHECK (is_positive IN (0, 1)),
    is_negative INTEGER NOT NULL CHECK (is_negative IN (0, 1)),
    split TEXT NOT NULL
        CHECK (split IN ('train', 'validation', 'test'))
);

CREATE INDEX IF NOT EXISTS idx_reviews_rating
ON reviews(rating);

CREATE INDEX IF NOT EXISTS idx_reviews_sentiment
ON reviews(sentiment);

CREATE INDEX IF NOT EXISTS idx_reviews_split
ON reviews(split);

CREATE INDEX IF NOT EXISTS idx_reviews_word_count
ON reviews(word_count);

CREATE VIEW IF NOT EXISTS sentiment_summary AS
SELECT
    split,
    sentiment,
    COUNT(*) AS review_count,
    ROUND(AVG(rating), 3) AS avg_rating,
    ROUND(AVG(word_count), 2) AS avg_word_count,
    ROUND(AVG(char_count), 2) AS avg_char_count
FROM reviews
GROUP BY split, sentiment;
