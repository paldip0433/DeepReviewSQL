-- rating_distribution
SELECT
            rating,
            COUNT(*) AS review_count,
            ROUND(
                100.0 * COUNT(*) / SUM(COUNT(*)) OVER (),
                2
            ) AS percentage
        FROM reviews
        WHERE split = 'train'
        GROUP BY rating
        ORDER BY rating;

-- sentiment_distribution
SELECT
            sentiment,
            COUNT(*) AS review_count,
            ROUND(
                100.0 * COUNT(*) / SUM(COUNT(*)) OVER (),
                2
            ) AS percentage
        FROM reviews
        WHERE split = 'train'
        GROUP BY sentiment
        ORDER BY sentiment_id;

-- sentiment_statistics
SELECT
            sentiment,
            COUNT(*) AS review_count,
            ROUND(AVG(rating), 3) AS avg_rating,
            ROUND(AVG(word_count), 2) AS avg_word_count,
            ROUND(AVG(char_count), 2) AS avg_char_count,
            MIN(word_count) AS min_words,
            MAX(word_count) AS max_words
        FROM reviews
        WHERE split = 'train'
        GROUP BY sentiment
        ORDER BY sentiment_id;

-- review_length_distribution
WITH length_groups AS (
            SELECT
                CASE
                    WHEN word_count <= 50 THEN '0-50'
                    WHEN word_count <= 100 THEN '51-100'
                    WHEN word_count <= 200 THEN '101-200'
                    WHEN word_count <= 300 THEN '201-300'
                    ELSE '300+'
                END AS length_group
            FROM reviews
            WHERE split = 'train'
        )
        SELECT
            length_group,
            COUNT(*) AS review_count,
            ROUND(
                100.0 * COUNT(*) / SUM(COUNT(*)) OVER (),
                2
            ) AS percentage
        FROM length_groups
        GROUP BY length_group;

-- rating_statistics
SELECT
            rating,
            COUNT(*) AS review_count,
            ROUND(AVG(word_count), 2) AS avg_word_count,
            ROUND(AVG(char_count), 2) AS avg_char_count
        FROM reviews
        WHERE split = 'train'
        GROUP BY rating
        ORDER BY rating;

-- sentiment_length_analysis
WITH grouped_reviews AS (
            SELECT
                sentiment,
                CASE
                    WHEN word_count <= 50 THEN '0-50'
                    WHEN word_count <= 100 THEN '51-100'
                    WHEN word_count <= 200 THEN '101-200'
                    WHEN word_count <= 300 THEN '201-300'
                    ELSE '300+'
                END AS length_group
            FROM reviews
            WHERE split = 'train'
        )
        SELECT
            sentiment,
            length_group,
            COUNT(*) AS review_count,
            ROUND(
                100.0 * COUNT(*) /
                SUM(COUNT(*)) OVER (PARTITION BY sentiment),
                2
            ) AS percentage
        FROM grouped_reviews
        GROUP BY sentiment, length_group;

-- sentiment_ranking
WITH sentiment_stats AS (
            SELECT
                sentiment,
                COUNT(*) AS review_count,
                ROUND(AVG(word_count), 2) AS avg_word_count
            FROM reviews
            WHERE split = 'train'
            GROUP BY sentiment
        )
        SELECT *,
            DENSE_RANK() OVER (
                ORDER BY review_count DESC
            ) AS frequency_rank,
            DENSE_RANK() OVER (
                ORDER BY avg_word_count DESC
            ) AS length_rank
        FROM sentiment_stats;

-- rating_cumulative_distribution
WITH rating_counts AS (
            SELECT
                rating,
                COUNT(*) AS review_count
            FROM reviews
            WHERE split = 'train'
            GROUP BY rating
        )
        SELECT
            rating,
            review_count,
            SUM(review_count) OVER (
                ORDER BY rating
            ) AS cumulative_count,
            ROUND(
                100.0 * SUM(review_count) OVER (
                    ORDER BY rating
                ) / SUM(review_count) OVER (),
                2
            ) AS cumulative_percentage
        FROM rating_counts
        ORDER BY rating;