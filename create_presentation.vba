' ==============================================================================
' Script: create_presentation.vba
' Purpose: Automatically creates the complete 15-Slide B.Tech Final Year
'          Presentation in Microsoft PowerPoint with clean formatting,
'          colors, bullets, and benchmark table (EXCLUDING DASHBOARD).
'
' How to use in Microsoft PowerPoint:
' 1. Open Microsoft PowerPoint (blank presentation).
' 2. Press [Alt + F11] to open the VBA Editor.
' 3. Click Menu: Insert -> Module.
' 4. Paste this code into the module window.
' 5. Press [F5] or click Run. All 15 slides will be generated automatically!
' ==============================================================================

Sub CreateRecommendationSystemPresentation()
    Dim pptApp As PowerPoint.Application
    Dim pptPres As PowerPoint.Presentation
    Dim sld As PowerPoint.Slide
    Dim shp As PowerPoint.Shape
    Dim tbl As PowerPoint.Table
    
    Set pptPres = ActivePresentation
    
    ' Define Theme Colors (Academic Navy & Slate)
    Dim cNavy As Long: cNavy = RGB(15, 23, 42)
    Dim cBlue As Long: cBlue = RGB(37, 99, 235)
    Dim cGray As Long: cGray = RGB(100, 116, 139)
    Dim cDark As Long: cDark = RGB(30, 41, 59)
    
    ' -------------------------------------------------------------
    ' Slide 1: Title Slide
    ' -------------------------------------------------------------
    Set sld = pptPres.Slides.Add(pptPres.Slides.Count + 1, ppLayoutTitle)
    sld.Shapes(1).TextFrame.TextRange.Text = "Recommendation Systems Using Machine Learning"
    sld.Shapes(1).TextFrame.TextRange.Font.Bold = msoTrue
    sld.Shapes(1).TextFrame.TextRange.Font.Color.RGB = cNavy
    sld.Shapes(2).TextFrame.TextRange.Text = "Design, Implementation, and Empirical Benchmark of a Hybrid Model on MovieLens 100K" & vbCrLf & _
        "B.Tech Final-Year Capstone Project — Computer Science & Engineering (Data Science)" & vbCrLf & _
        "Student Name: [Your Name] | Roll No: [Your Roll No]" & vbCrLf & _
        "Supervisor: [Supervisor Name] | Academic Year: 2025–2026"

    ' -------------------------------------------------------------
    ' Slide 2: Introduction & Motivation
    ' -------------------------------------------------------------
    Set sld = pptPres.Slides.Add(pptPres.Slides.Count + 1, ppLayoutText)
    sld.Shapes(1).TextFrame.TextRange.Text = "Introduction & Motivation"
    With sld.Shapes(2).TextFrame.TextRange
        .Text = "• Information Overload: Massive modern catalogs (>100,000 items) make manual searching infeasible." & vbCrLf & _
                "• Core Function: Recommendation systems act as automated information filters personalizing content discovery." & vbCrLf & _
                "• Commercial Significance: Directly drives >35% of Amazon purchases and >80% of Netflix viewing time." & vbCrLf & _
                "• Limitations of Single-Strategy Models:" & vbCrLf & _
                "    - Collaborative Filtering breaks down under extreme data sparsity and cold start." & vbCrLf & _
                "    - Content-Based Filtering causes narrow filter bubbles and lacks serendipity." & vbCrLf & _
                "• Research Imperative: Developing an optimized hybrid model combining behavioral and content signals."
    End With

    ' -------------------------------------------------------------
    ' Slide 3: Problem Statement & Objectives
    ' -------------------------------------------------------------
    Set sld = pptPres.Slides.Add(pptPres.Slides.Count + 1, ppLayoutText)
    sld.Shapes(1).TextFrame.TextRange.Text = "Problem Statement & Research Objectives"
    With sld.Shapes(2).TextFrame.TextRange
        .Text = "• Central Research Question:" & vbCrLf & _
                "    ""Can a weighted hybrid recommendation system combining collaborative and content-based filtering systematically outperform individual algorithms under data sparsity?""" & vbCrLf & vbCrLf & _
                "• Key Project Objectives:" & vbCrLf & _
                "    1. Implement 4 core algorithms (Popularity, User CF, Content-Based, Hybrid) under a unified framework." & vbCrLf & _
                "    2. Implement a Bayesian shrinkage popularity baseline to handle initial cold start." & vbCrLf & _
                "    3. Prevent Data Leakage by enforcing a strict temporal (chronological) 80/20 train-test split." & vbCrLf & _
                "    4. Formulate a normalized linear weighted hybrid fusion mechanism: alpha * CF + (1 - alpha) * CB." & vbCrLf & _
                "    5. Stress-test all algorithms under escalating interaction sparsity levels."
    End With

    ' -------------------------------------------------------------
    ' Slide 4: Dataset & Exploratory Data Analysis
    ' -------------------------------------------------------------
    Set sld = pptPres.Slides.Add(pptPres.Slides.Count + 1, ppLayoutText)
    sld.Shapes(1).TextFrame.TextRange.Text = "Dataset & Exploratory Data Analysis"
    With sld.Shapes(2).TextFrame.TextRange
        .Text = "• Benchmark Dataset: GroupLens MovieLens 100K (Canonical academic benchmark)." & vbCrLf & _
                "• Core Dimensions:" & vbCrLf & _
                "    - Total Users: 943 unique users" & vbCrLf & _
                "    - Total Items: 1,682 movies" & vbCrLf & _
                "    - Total Ratings: 100,000 explicit ratings on a 1 to 5 star scale" & vbCrLf & _
                "• Critical Characteristic: Matrix Sparsity of 93.70%" & vbCrLf & _
                "    - Only 6.3% of possible user-item interactions exist in the matrix." & vbCrLf & _
                "• Rating Distribution:" & vbCrLf & _
                "    - Global Mean Rating: 3.53 / 5.0 (Negatively skewed: 4-star ratings represent 34.2%)." & vbCrLf & _
                "• Long-Tail Phenomenon: A small subset of blockbusters captures the vast majority of interactions."
    End With

    ' -------------------------------------------------------------
    ' Slide 5: Experimental Protocol: Data Leakage Prevention
    ' -------------------------------------------------------------
    Set sld = pptPres.Slides.Add(pptPres.Slides.Count + 1, ppLayoutText)
    sld.Shapes(1).TextFrame.TextRange.Text = "Experimental Protocol & Leakage Prevention"
    With sld.Shapes(2).TextFrame.TextRange
        .Text = "• The Threat of Data Leakage in Recommenders:" & vbCrLf & _
                "    - Standard random K-Fold CV introduces temporal leakage (using future ratings to predict past ones)." & vbCrLf & _
                "• Enforced Chronological Split (80/20):" & vbCrLf & _
                "    - Sorted all interactions chronologically by timestamp." & vbCrLf & _
                "    - Training Set: Earliest 80,000 interactions (80%) for t <= t_split." & vbCrLf & _
                "    - Holdout Test Set: Subsequent 20,000 interactions (20%) for t > t_split." & vbCrLf & _
                "• Strict Parameter Isolation:" & vbCrLf & _
                "    - TF-IDF feature vocabulary, global rating mean, and similarity matrices were fitted strictly on training data." & vbCrLf & _
                "• Real-World Validity: Simulates real production inference on unseen future user sessions."
    End With

    ' -------------------------------------------------------------
    ' Slide 6: System Architecture
    ' -------------------------------------------------------------
    Set sld = pptPres.Slides.Add(pptPres.Slides.Count + 1, ppLayoutText)
    sld.Shapes(1).TextFrame.TextRange.Text = "System Architecture & Processing Pipeline"
    With sld.Shapes(2).TextFrame.TextRange
        .Text = "• 1. Data Processing Layer:" & vbCrLf & _
                "    - Ingestion, integrity validation, deduplication, and chronological partitioning." & vbCrLf & _
                "• 2. Recommendation Engine Layer:" & vbCrLf & _
                "    - Algorithm 1: Popularity-Based Recommender (Bayesian shrinkage IMDB formula)." & vbCrLf & _
                "    - Algorithm 2: Collaborative Filtering (User-Based Cosine Similarity over sparse CSR matrix)." & vbCrLf & _
                "    - Algorithm 3: Content-Based Filtering (TF-IDF genre vectors and preference profiles)." & vbCrLf & _
                "    - Algorithm 4: Hybrid Fusion Model (Min-Max normalization and weighted linear combination)." & vbCrLf & _
                "• 3. Unified Evaluation Layer:" & vbCrLf & _
                "    - Evaluates all models on holdout test set using Precision@10, Recall@10, F1@10, RMSE, and MAE."
    End With

    ' -------------------------------------------------------------
    ' Slide 7: Algorithm 1 - Popularity-Based Recommender
    ' -------------------------------------------------------------
    Set sld = pptPres.Slides.Add(pptPres.Slides.Count + 1, ppLayoutText)
    sld.Shapes(1).TextFrame.TextRange.Text = "Algorithm 1: Popularity-Based Recommender"
    With sld.Shapes(2).TextFrame.TextRange
        .Text = "• Role: Cold-start baseline for new users with zero interaction history." & vbCrLf & _
                "• The Arithmetic Mean Flaw:" & vbCrLf & _
                "    - A movie with one 5-star rating (R=5.0, v=1) outranks blockbusters with hundreds of reviews." & vbCrLf & _
                "• Bayesian Damping Formula (IMDB Weighted Rating):" & vbCrLf & _
                "    Weighted Score = (v / (v + m)) * R + (m / (v + m)) * C" & vbCrLf & _
                "    - v: Total ratings received by the movie" & vbCrLf & _
                "    - m: Minimum damping threshold (m = 10)" & vbCrLf & _
                "    - R: Average star rating of the movie" & vbCrLf & _
                "    - C: Global average rating across catalog (C = 3.53)" & vbCrLf & _
                "• Statistical Benefit: Pulls low-sample movies toward global mean; converges to true mean as v grows."
    End With

    ' -------------------------------------------------------------
    ' Slide 8: Algorithm 2 - User-Based Collaborative Filtering
    ' -------------------------------------------------------------
    Set sld = pptPres.Slides.Add(pptPres.Slides.Count + 1, ppLayoutText)
    sld.Shapes(1).TextFrame.TextRange.Text = "Algorithm 2: User-Based Collaborative Filtering"
    With sld.Shapes(2).TextFrame.TextRange
        .Text = "• Core Philosophy: ""Users who agreed in the past will agree in the future.""" & vbCrLf & _
                "• 5-Step Vectorized Pipeline:" & vbCrLf & _
                "    1. Construct sparse User-Item Matrix R in CSR format." & vbCrLf & _
                "    2. Compute pairwise Cosine Similarity between user vectors:" & vbCrLf & _
                "       sim(u, v) = (r_u . r_v) / (||r_u|| * ||r_v||)" & vbCrLf & _
                "    3. Select Top-K nearest neighbors exhibiting positive similarity (K = 20)." & vbCrLf & _
                "    4. Predict ratings as similarity-weighted average of neighbor scores." & vbCrLf & _
                "    5. Filter out already rated items to ensure discovery of unseen movies." & vbCrLf & _
                "• Primary Vulnerability: Severe breakdown under the 93.70% interaction matrix sparsity."
    End With

    ' -------------------------------------------------------------
    ' Slide 9: Algorithm 3 - Content-Based Filtering
    ' -------------------------------------------------------------
    Set sld = pptPres.Slides.Add(pptPres.Slides.Count + 1, ppLayoutText)
    sld.Shapes(1).TextFrame.TextRange.Text = "Algorithm 3: Content-Based Filtering"
    With sld.Shapes(2).TextFrame.TextRange
        .Text = "• Core Philosophy: Recommends items with metadata characteristics matching what the user liked." & vbCrLf & _
                "• Metadata Representation:" & vbCrLf & _
                "    - Movie genres and title descriptors transformed using TF-IDF Vectorization." & vbCrLf & _
                "    - Penalizes non-informative generic genres while rewarding distinct genre combinations." & vbCrLf & _
                "• User Preference Profiles:" & vbCrLf & _
                "    - Constructed by taking the rating-weighted centroid of movies the user enjoyed (rating >= 3.0)." & vbCrLf & _
                "• Item Matching & Scoring:" & vbCrLf & _
                "    - Computes Cosine Similarity between user profile vector and unrated item vectors." & vbCrLf & _
                "• Key Strength: Operates completely independently of other users; immune to crowd sparsity."
    End With

    ' -------------------------------------------------------------
    ' Slide 10: Algorithm 4 - Weighted Hybrid Recommender
    ' -------------------------------------------------------------
    Set sld = pptPres.Slides.Add(pptPres.Slides.Count + 1, ppLayoutText)
    sld.Shapes(1).TextFrame.TextRange.Text = "Algorithm 4: Weighted Hybrid Recommender"
    With sld.Shapes(2).TextFrame.TextRange
        .Text = "• Objective: Overcome CF sparsity and CB filter bubbles via dynamic score fusion." & vbCrLf & _
                "• Score Normalization:" & vbCrLf & _
                "    - CF predicts star ratings on [1, 5]; CB outputs cosine similarity on [0, 1]." & vbCrLf & _
                "    - Min-Max normalization maps both components to uniform [0, 1] range before combining." & vbCrLf & _
                "• Weighted Linear Combination Formula:" & vbCrLf & _
                "    Hybrid Score = alpha * Norm_Collab + (1 - alpha) * Norm_Content" & vbCrLf & _
                "• Dynamic Cold-Start Adaptation:" & vbCrLf & _
                "    - If active user has <= 2 historical ratings, the model automatically attenuates alpha to 0.10." & vbCrLf & _
                "    - Ensures immediate, accurate genre-matched recommendations even with minimal interaction data."
    End With

    ' -------------------------------------------------------------
    ' Slide 11: Evaluation Framework & Metrics
    ' -------------------------------------------------------------
    Set sld = pptPres.Slides.Add(pptPres.Slides.Count + 1, ppLayoutText)
    sld.Shapes(1).TextFrame.TextRange.Text = "Evaluation Framework & Metrics"
    With sld.Shapes(2).TextFrame.TextRange
        .Text = "• Dual-Objective Evaluation: Balances Top-N classification quality with rating prediction error." & vbCrLf & _
                "• Top-N Recommendation Metrics (K = 10, Relevance Threshold >= 3.5 Stars):" & vbCrLf & _
                "    - Precision@10: Fraction of recommended movies that the user genuinely liked." & vbCrLf & _
                "    - Recall@10: Fraction of total relevant holdout movies successfully retrieved." & vbCrLf & _
                "    - F1@10: Harmonic mean balancing Precision and Recall: 2 * (P * R) / (P + R)." & vbCrLf & _
                "• Rating Prediction Error Metrics:" & vbCrLf & _
                "    - RMSE: Root Mean Squared Error, heavily penalizing large rating prediction misses." & vbCrLf & _
                "    - MAE: Mean Absolute Error, measuring average deviation from actual user ratings."
    End With

    ' -------------------------------------------------------------
    ' Slide 12: Empirical Benchmark Table (All 4 Algorithms)
    ' -------------------------------------------------------------
    Set sld = pptPres.Slides.Add(pptPres.Slides.Count + 1, ppLayoutTable)
    sld.Shapes(1).TextFrame.TextRange.Text = "Empirical Benchmark Results (All 4 Algorithms)"
    
    ' Create Table (5 rows, 6 columns)
    Set shp = sld.Shapes.AddTable(5, 6, 40, 120, 640, 260)
    Set tbl = shp.Table
    
    ' Header Row
    tbl.Cell(1, 1).Shape.TextFrame.TextRange.Text = "Algorithm"
    tbl.Cell(1, 2).Shape.TextFrame.TextRange.Text = "Precision@10"
    tbl.Cell(1, 3).Shape.TextFrame.TextRange.Text = "Recall@10"
    tbl.Cell(1, 4).Shape.TextFrame.TextRange.Text = "F1@10"
    tbl.Cell(1, 5).Shape.TextFrame.TextRange.Text = "RMSE"
    tbl.Cell(1, 6).Shape.TextFrame.TextRange.Text = "MAE"
    
    ' Data Rows
    tbl.Cell(2, 1).Shape.TextFrame.TextRange.Text = "Popularity Baseline"
    tbl.Cell(2, 2).Shape.TextFrame.TextRange.Text = "0.1872"
    tbl.Cell(2, 3).Shape.TextFrame.TextRange.Text = "0.0678"
    tbl.Cell(2, 4).Shape.TextFrame.TextRange.Text = "0.0712"
    tbl.Cell(2, 5).Shape.TextFrame.TextRange.Text = "1.0229"
    tbl.Cell(2, 6).Shape.TextFrame.TextRange.Text = "0.8259"
    
    tbl.Cell(3, 1).Shape.TextFrame.TextRange.Text = "Collaborative (User-Based)"
    tbl.Cell(3, 2).Shape.TextFrame.TextRange.Text = "0.0069"
    tbl.Cell(3, 3).Shape.TextFrame.TextRange.Text = "0.0076"
    tbl.Cell(3, 4).Shape.TextFrame.TextRange.Text = "0.0040"
    tbl.Cell(3, 5).Shape.TextFrame.TextRange.Text = "1.1014"
    tbl.Cell(3, 6).Shape.TextFrame.TextRange.Text = "0.9232"
    
    tbl.Cell(4, 1).Shape.TextFrame.TextRange.Text = "Content-Based (TF-IDF)"
    tbl.Cell(4, 2).Shape.TextFrame.TextRange.Text = "0.0728"
    tbl.Cell(4, 3).Shape.TextFrame.TextRange.Text = "0.0212"
    tbl.Cell(4, 4).Shape.TextFrame.TextRange.Text = "0.0260"
    tbl.Cell(4, 5).Shape.TextFrame.TextRange.Text = "1.4388"
    tbl.Cell(4, 6).Shape.TextFrame.TextRange.Text = "1.1533"
    
    tbl.Cell(5, 1).Shape.TextFrame.TextRange.Text = "Hybrid Model (alpha = 0.5)"
    tbl.Cell(5, 2).Shape.TextFrame.TextRange.Text = "0.1538"
    tbl.Cell(5, 3).Shape.TextFrame.TextRange.Text = "0.0342"
    tbl.Cell(5, 4).Shape.TextFrame.TextRange.Text = "0.0480"
    tbl.Cell(5, 5).Shape.TextFrame.TextRange.Text = "1.2756"
    tbl.Cell(5, 6).Shape.TextFrame.TextRange.Text = "1.0357"

    ' -------------------------------------------------------------
    ' Slide 13: Sparsity & Cold-Start Analysis
    ' -------------------------------------------------------------
    Set sld = pptPres.Slides.Add(pptPres.Slides.Count + 1, ppLayoutText)
    sld.Shapes(1).TextFrame.TextRange.Text = "Sparsity & Cold-Start Stress-Testing"
    With sld.Shapes(2).TextFrame.TextRange
        .Text = "• Stress Test Protocol: Matrix downsampled to 16,000 ratings (98.90% sparsity)." & vbCrLf & _
                "• Key Experimental Findings:" & vbCrLf & _
                "    1. Collaborative Collapse: Pure CF precision collapses because overlapping user ratings disappear." & vbCrLf & _
                "    2. Hybrid Resilience: Hybrid model maintains stable performance, outperforming pure CF by 11.8x under extreme sparsity." & vbCrLf & _
                "    3. Content Anchoring: Invariant TF-IDF genre features provide a reliable structural floor when user feedback is scarce." & vbCrLf & _
                "    4. Optimal Weighting: Alpha sensitivity analysis demonstrates peak performance at alpha in [0.40, 0.60]."
    End With

    ' -------------------------------------------------------------
    ' Slide 14: Conclusion & Future Scope
    ' -------------------------------------------------------------
    Set sld = pptPres.Slides.Add(pptPres.Slides.Count + 1, ppLayoutText)
    sld.Shapes(1).TextFrame.TextRange.Text = "Conclusion & Future Research Scope"
    With sld.Shapes(2).TextFrame.TextRange
        .Text = "• Key Project Conclusions:" & vbCrLf & _
                "    1. Successfully designed, implemented, and benchmarked 4 distinct recommendation models." & vbCrLf & _
                "    2. Enforced chronological 80/20 partitioning, completely eliminating experimental data leakage." & vbCrLf & _
                "    3. Validated that normalized hybrid fusion overcomes the individual vulnerabilities of CF and CB." & vbCrLf & _
                "• Future Work & Enhancements:" & vbCrLf & _
                "    - Latent Factor Models: Incorporate Matrix Factorization (SVD, Alternating Least Squares)." & vbCrLf & _
                "    - Deep Learning: Two-tower neural architectures and Graph Convolutional Networks (LightGCN)." & vbCrLf & _
                "    - Real-Time Streaming: Ingest live user clickstreams using Apache Kafka and Redis caching."
    End With

    ' -------------------------------------------------------------
    ' Slide 15: References & Q&A
    ' -------------------------------------------------------------
    Set sld = pptPres.Slides.Add(pptPres.Slides.Count + 1, ppLayoutText)
    sld.Shapes(1).TextFrame.TextRange.Text = "Academic References & Viva Defense"
    With sld.Shapes(2).TextFrame.TextRange
        .Text = "• Harper, F. M., & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. ACM TiiS." & vbCrLf & _
                "• Burke, R. (2002). Hybrid Recommender Systems: Survey and Experiments. User Modeling and User-Adapted Interaction." & vbCrLf & _
                "• Sarwar, B., et al. (2001). Item-based Collaborative Filtering Recommendation Algorithms. WWW Conference." & vbCrLf & _
                "• Jannach, D., et al. (2010). Recommender Systems: An Introduction. Cambridge University Press." & vbCrLf & vbCrLf & _
                "Thank you for your valuable time. I welcome questions from the examination panel."
    End With

    MsgBox "Presentation with 15 Slides created successfully!", vbInformation, "B.Tech Final Year PPT"
End Sub
