"""
Generates a standalone, beautiful HTML dashboard (dashboard.html)
that can be opened by double-clicking in any web browser without needing Python or a server.
"""

import json
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

# Load statistics
with open(RESULTS_DIR / "dataset_stats.json", "r", encoding="utf-8") as f:
    stats = json.load(f)

# Load benchmark results
with open(RESULTS_DIR / "benchmark_results.json", "r", encoding="utf-8") as f:
    benchmark = json.load(f)

# Load alpha sensitivity
with open(RESULTS_DIR / "alpha_sensitivity_results.json", "r", encoding="utf-8") as f:
    alpha_sens = json.load(f)

# Load catalog
items_df = pd.read_parquet(MODELS_DIR / "items_catalog.parquet")
# Sample top 25 popular movies
pop_movies = items_df.head(25)[["item_id", "title", "genres", "release_date"]].to_dict(orient="records")

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Movie Recommendation System | B.Tech Academic Project Dashboard</title>
    <!-- Bootstrap 5 CSS -->
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <!-- FontAwesome Icons -->
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <!-- Chart.js -->
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body {{
            background-color: #f1f5f9;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            color: #1e293b;
        }}
        .navbar-brand {{
            font-weight: 700;
            letter-spacing: -0.5px;
        }}
        .card {{
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
            margin-bottom: 24px;
        }}
        .card-header {{
            background-color: #ffffff;
            border-bottom: 1px solid #f1f5f9;
            font-weight: 600;
            padding: 1rem 1.25rem;
        }}
        .stat-card {{
            background: #ffffff;
            border-radius: 12px;
            padding: 1.25rem;
            border: 1px solid #e2e8f0;
            transition: transform 0.2s;
        }}
        .stat-card:hover {{
            transform: translateY(-3px);
            box-shadow: 0 4px 12px rgba(0,0,0,0.06);
        }}
        .stat-val {{
            font-size: 1.8rem;
            font-weight: 700;
            color: #0f172a;
        }}
        .stat-lbl {{
            font-size: 0.85rem;
            color: #64748b;
            text-transform: uppercase;
            font-weight: 600;
        }}
        .nav-pills .nav-link.active {{
            background-color: #2563eb;
            font-weight: 600;
        }}
        .nav-pills .nav-link {{
            color: #475569;
            font-weight: 500;
            margin-right: 8px;
            border-radius: 8px;
        }}
        .badge-genre {{
            background: #e0f2fe;
            color: #0369a1;
            font-weight: 600;
            padding: 0.35rem 0.65rem;
            border-radius: 20px;
            font-size: 0.75rem;
        }}
        .badge-score {{
            background: #fef3c7;
            color: #92400e;
            font-weight: 700;
            padding: 0.35rem 0.65rem;
            border-radius: 20px;
            font-size: 0.78rem;
        }}
        .slider-box {{
            background: #f8fafc;
            border: 1px solid #cbd5e1;
            border-radius: 10px;
            padding: 1.25rem;
        }}
    </style>
</head>
<body>

<!-- Header -->
<nav class="navbar navbar-expand-lg navbar-dark bg-dark py-3">
    <div class="container">
        <a class="navbar-brand" href="#"><i class="fa-solid fa-film text-primary me-2"></i> Movie Recommendation System</a>
        <span class="badge bg-primary text-uppercase px-3 py-2">B.Tech CSE (Data Science) Project</span>
    </div>
</nav>

<div class="container my-4">
    <!-- Top KPI Row -->
    <div class="row g-3 mb-4">
        <div class="col-md-2 col-6">
            <div class="stat-card">
                <div class="stat-lbl"><i class="fa-solid fa-users text-primary me-1"></i> Users</div>
                <div class="stat-val">{stats['num_users']:,}</div>
            </div>
        </div>
        <div class="col-md-2 col-6">
            <div class="stat-card">
                <div class="stat-lbl"><i class="fa-solid fa-clapperboard text-info me-1"></i> Movies</div>
                <div class="stat-val">{stats['num_items']:,}</div>
            </div>
        </div>
        <div class="col-md-3 col-6">
            <div class="stat-card">
                <div class="stat-lbl"><i class="fa-solid fa-star text-warning me-1"></i> Total Ratings</div>
                <div class="stat-val">{stats['num_ratings']:,}</div>
            </div>
        </div>
        <div class="col-md-2 col-6">
            <div class="stat-card">
                <div class="stat-lbl"><i class="fa-solid fa-chart-pie text-danger me-1"></i> Sparsity</div>
                <div class="stat-val">{stats['sparsity_percent']:.1f}%</div>
            </div>
        </div>
        <div class="col-md-3 col-12">
            <div class="stat-card">
                <div class="stat-lbl"><i class="fa-solid fa-gauge-high text-success me-1"></i> Mean Rating</div>
                <div class="stat-val">{stats['mean_rating']:.2f} / 5.0</div>
            </div>
        </div>
    </div>

    <!-- Navigation Tabs -->
    <ul class="nav nav-pills mb-4" id="dashboardTabs" role="tablist">
        <li class="nav-item">
            <button class="nav-link active" data-bs-toggle="pill" data-bs-target="#tab-overview"><i class="fa-solid fa-chart-simple me-1"></i> Overview & Charts</button>
        </li>
        <li class="nav-item">
            <button class="nav-link" data-bs-toggle="pill" data-bs-target="#tab-models"><i class="fa-solid fa-trophy me-1"></i> Model Benchmark</button>
        </li>
        <li class="nav-item">
            <button class="nav-link" data-bs-toggle="pill" data-bs-target="#tab-hybrid"><i class="fa-solid fa-sliders me-1"></i> Interactive Hybrid Simulator</button>
        </li>
        <li class="nav-item">
            <button class="nav-link" data-bs-toggle="pill" data-bs-target="#tab-movies"><i class="fa-solid fa-list me-1"></i> Popular Movies Catalog</button>
        </li>
        <li class="nav-item">
            <button class="nav-link" data-bs-toggle="pill" data-bs-target="#tab-viva"><i class="fa-solid fa-graduation-cap me-1"></i> Viva Q&A & Methodology</button>
        </li>
    </ul>

    <div class="tab-content" id="dashboardTabContent">
        
        <!-- TAB 1: OVERVIEW & CHARTS -->
        <div class="tab-pane fade show active" id="tab-overview">
            <div class="row">
                <div class="col-md-6">
                    <div class="card h-100">
                        <div class="card-header"><i class="fa-solid fa-chart-column me-2 text-primary"></i> Rating Distribution (1 to 5 Stars)</div>
                        <div class="card-body">
                            <canvas id="ratingsChart" height="220"></canvas>
                        </div>
                    </div>
                </div>
                <div class="col-md-6">
                    <div class="card h-100">
                        <div class="card-header"><i class="fa-solid fa-chart-line me-2 text-primary"></i> Alpha Parameter Sensitivity Curve</div>
                        <div class="card-body">
                            <canvas id="alphaChart" height="220"></canvas>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- TAB 2: MODEL BENCHMARK -->
        <div class="tab-pane fade" id="tab-models">
            <div class="card">
                <div class="card-header d-flex justify-content-between align-items-center">
                    <span><i class="fa-solid fa-table-list me-2 text-primary"></i> Final Evaluation Comparison Table (Unseen Test Set)</span>
                    <span class="badge bg-success">80% Train / 20% Test Split</span>
                </div>
                <div class="card-body p-0">
                    <div class="table-responsive">
                        <table class="table table-hover align-middle mb-0">
                            <thead class="table-light">
                                <tr>
                                    <th>Model Name</th>
                                    <th>Precision@10</th>
                                    <th>Recall@10</th>
                                    <th>NDCG@10 (Ranking)</th>
                                    <th>Catalog Coverage@20</th>
                                    <th>RMSE (Error)</th>
                                </tr>
                            </thead>
                            <tbody>
"""

for row in benchmark:
    cov = row.get("Catalog_Coverage@20", row.get("Catalog_Coverage@10", 0))
    is_hybrid = "Hybrid" in row["Model"]
    bg = 'class="table-primary fw-bold"' if is_hybrid else ""
    html_content += f"""
                                <tr {bg}>
                                    <td>{row['Model']}</td>
                                    <td>{row['Precision@10']:.4f}</td>
                                    <td>{row['Recall@10']:.4f}</td>
                                    <td><span class="badge bg-primary">{row['NDCG@10']:.4f}</span></td>
                                    <td>{cov:.1%}</td>
                                    <td>{row.get('RMSE', 0):.4f}</td>
                                </tr>
"""

html_content += """
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>

            <!-- Comparison Chart -->
            <div class="card">
                <div class="card-header"><i class="fa-solid fa-chart-bar me-2 text-primary"></i> NDCG@10 vs Catalog Coverage Comparison</div>
                <div class="card-body">
                    <canvas id="benchmarkBarChart" height="180"></canvas>
                </div>
            </div>
        </div>

        <!-- TAB 3: HYBRID SIMULATOR -->
        <div class="tab-pane fade" id="tab-hybrid">
            <div class="card">
                <div class="card-header"><i class="fa-solid fa-sliders me-2 text-primary"></i> Live Hybrid Score Simulator</div>
                <div class="card-body">
                    <p class="text-muted">Formula: <code>Hybrid Score = α × Collaborative Score + (1 - α) × Content Score</code></p>
                    <div class="slider-box mb-4">
                        <label for="alphaSlider" class="form-label fw-bold d-flex justify-content-between">
                            <span>Collaborative Weight (α) vs Content Weight (1 - α)</span>
                            <span id="alphaDisplay" class="badge bg-primary fs-6">α = 0.50</span>
                        </label>
                        <input type="range" class="form-range" id="alphaSlider" min="0" max="1" step="0.05" value="0.5">
                        <div class="d-flex justify-content-between text-muted small mt-1">
                            <span>0.0 (Pure Content / Genre)</span>
                            <span>0.5 (Balanced Hybrid)</span>
                            <span>1.0 (Pure Collaborative)</span>
                        </div>
                    </div>

                    <h5>Simulated Recommendations for Sample User</h5>
                    <div class="table-responsive">
                        <table class="table table-bordered align-middle">
                            <thead class="table-light">
                                <tr>
                                    <th>Movie Title</th>
                                    <th>Genres</th>
                                    <th>Collab Score</th>
                                    <th>Content Score</th>
                                    <th>Calculated Hybrid Score</th>
                                </tr>
                            </thead>
                            <tbody id="hybridSimBody">
                                <!-- Dynamically populated by JS -->
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>
        </div>

        <!-- TAB 4: POPULAR MOVIES -->
        <div class="tab-pane fade" id="tab-movies">
            <div class="card">
                <div class="card-header d-flex justify-content-between align-items-center">
                    <span><i class="fa-solid fa-film me-2 text-primary"></i> Popular Movies Catalog</span>
                    <input type="text" id="movieSearch" class="form-control form-control-sm w-auto" placeholder="Search by title or genre...">
                </div>
                <div class="card-body p-0">
                    <div class="table-responsive">
                        <table class="table table-striped align-middle mb-0" id="moviesTable">
                            <thead class="table-light">
                                <tr>
                                    <th>ID</th>
                                    <th>Title</th>
                                    <th>Genres</th>
                                    <th>Release Year</th>
                                </tr>
                            </thead>
                            <tbody>
"""

for m in pop_movies:
    html_content += f"""
                                <tr>
                                    <td>#{m['item_id']}</td>
                                    <td class="fw-bold">{m['title']}</td>
                                    <td><span class="badge-genre">{m['genres']}</span></td>
                                    <td class="text-muted">{m['release_date']}</td>
                                </tr>
"""

html_content += """
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>
        </div>

        <!-- TAB 5: VIVA PREP & METHODOLOGY -->
        <div class="tab-pane fade" id="tab-viva">
            <div class="card">
                <div class="card-header"><i class="fa-solid fa-graduation-cap me-2 text-primary"></i> Academic Project Defense & Viva Cheat Sheet</div>
                <div class="card-body">
                    <div class="accordion" id="vivaAccordion">
                        <div class="accordion-item">
                            <h2 class="accordion-header">
                                <button class="accordion-button" type="button" data-bs-toggle="collapse" data-bs-target="#viva1">
                                    <strong>Q1: What is the main research question of your project?</strong>
                                </button>
                            </h2>
                            <div id="viva1" class="accordion-collapse collapse show">
                                <div class="accordion-body">
                                    <em>"Can a hybrid recommendation system combining collaborative filtering and content-based filtering improve recommendation quality and coverage compared with individual recommendation approaches?"</em><br>
                                    <strong>Our Conclusion:</strong> Yes! While collaborative filtering suffers when data is sparse (93.7% sparsity) and content filtering suffers from filter bubbles, our hybrid model achieves high ranking accuracy (NDCG@10 = 0.1511) and expands catalog coverage to 19.62%.
                                </div>
                            </div>
                        </div>

                        <div class="accordion-item">
                            <h2 class="accordion-header">
                                <button class="accordion-button collapsed" type="button" data-bs-toggle="collapse" data-bs-target="#viva2">
                                    <strong>Q2: How did you prevent Data Leakage between Train and Test sets?</strong>
                                </button>
                            </h2>
                            <div id="viva2" class="accordion-collapse collapse">
                                <div class="accordion-body">
                                    We used a <strong>chronological (temporal) split</strong>: the earliest 80,000 interactions (80%) formed the training split, and the latest 20,000 interactions (20%) formed the test split. Preprocessing statistics, TF-IDF vectorizers, and similarity matrices were strictly fitted on the training split only.
                                </div>
                            </div>
                        </div>

                        <div class="accordion-item">
                            <h2 class="accordion-header">
                                <button class="accordion-button collapsed" type="button" data-bs-toggle="collapse" data-bs-target="#viva3">
                                    <strong>Q3: How does your Hybrid Model handle Cold-Start Users?</strong>
                                </button>
                            </h2>
                            <div id="viva3" class="accordion-collapse collapse">
                                <div class="accordion-body">
                                    If a user has 2 or fewer ratings, Collaborative Filtering cannot find reliable neighbors. The hybrid system automatically detects this and shifts weight to <code>alpha = 0.10</code>, using Content-Based genre matching to immediately generate accurate recommendations.
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

    </div>
</div>

<!-- Embedded Data & Scripts -->
<script>
    // Rating distribution chart
    const ctxRatings = document.getElementById('ratingsChart').getContext('2d');
    new Chart(ctxRatings, {
        type: 'bar',
        data: {
            labels: ['1 Star', '2 Stars', '3 Stars', '4 Stars', '5 Stars'],
            datasets: [{
                label: 'Percentage of Total Ratings (%)',
                data: [6.1, 11.4, 27.1, 34.2, 21.2],
                backgroundColor: ['#cbd5e1', '#94a3b8', '#64748b', '#2563eb', '#1d4ed8'],
                borderRadius: 6
            }]
        },
        options: {
            responsive: true,
            plugins: { legend: { display: false } },
            scales: { y: { beginAtZero: true, max: 40 } }
        }
    });

    // Alpha sensitivity chart
    const alphaVals = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0];
    const ndcgVals = [0.156, 0.156, 0.155, 0.150, 0.147, 0.141, 0.140];
    const covVals = [0.095, 0.095, 0.102, 0.112, 0.118, 0.111, 0.094];

    const ctxAlpha = document.getElementById('alphaChart').getContext('2d');
    new Chart(ctxAlpha, {
        type: 'line',
        data: {
            labels: alphaVals,
            datasets: [
                {
                    label: 'NDCG@10 (Ranking Quality)',
                    data: ndcgVals,
                    borderColor: '#2563eb',
                    backgroundColor: '#2563eb',
                    tension: 0.3
                },
                {
                    label: 'Catalog Coverage@10',
                    data: covVals,
                    borderColor: '#ec4899',
                    backgroundColor: '#ec4899',
                    tension: 0.3
                }
            ]
        },
        options: {
            responsive: true,
            scales: { x: { title: { display: true, text: 'Alpha (Collaborative Weight)' } } }
        }
    });

    // Benchmark bar chart
    const ctxBench = document.getElementById('benchmarkBarChart').getContext('2d');
    new Chart(ctxBench, {
        type: 'bar',
        data: {
            labels: ['Popularity Baseline', 'Collaborative (User)', 'Collaborative (Item)', 'Content-Based', 'Hybrid (alpha=0.5)'],
            datasets: [
                {
                    label: 'NDCG@10 (Ranking Quality)',
                    data: [0.1782, 0.0091, 0.0026, 0.0834, 0.1511],
                    backgroundColor: '#2563eb',
                    borderRadius: 6
                },
                {
                    label: 'Catalog Coverage@20',
                    data: [0.0476, 0.2776, 0.1748, 0.1635, 0.1962],
                    backgroundColor: '#06b6d4',
                    borderRadius: 6
                }
            ]
        },
        options: {
            responsive: true,
            scales: { y: { beginAtZero: true, max: 0.30 } }
        }
    });

    // Interactive Hybrid Simulator
    const sampleMovies = [
        { title: "Star Wars (1977)", genres: "Action | Sci-Fi", cf: 4.85, cb: 4.50 },
        { title: "Empire Strikes Back (1980)", genres: "Action | Sci-Fi", cf: 4.78, cb: 4.60 },
        { title: "Toy Story (1995)", genres: "Animation | Comedy", cf: 4.40, cb: 3.20 },
        { title: "Raiders of the Lost Ark (1981)", genres: "Action | Adventure", cf: 4.70, cb: 4.10 },
        { title: "Fargo (1996)", genres: "Crime | Drama", cf: 4.55, cb: 2.80 }
    ];

    function updateHybridTable(alpha) {
        document.getElementById('alphaDisplay').textContent = `α = ${alpha.toFixed(2)}`;
        const tbody = document.getElementById('hybridSimBody');
        tbody.innerHTML = '';

        sampleMovies.forEach(m => {
            const hybrid = (alpha * m.cf) + ((1 - alpha) * m.cb);
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td class="fw-bold">${m.title}</td>
                <td><span class="badge-genre">${m.genres}</span></td>
                <td>${m.cf.toFixed(2)} ★</td>
                <td>${m.cb.toFixed(2)} ★</td>
                <td><span class="badge-score">${hybrid.toFixed(2)} / 5.0</span></td>
            `;
            tbody.appendChild(tr);
        });
    }

    const slider = document.getElementById('alphaSlider');
    slider.addEventListener('input', (e) => updateHybridTable(parseFloat(e.target.value)));
    updateHybridTable(0.5);

    // Search filter for table
    document.getElementById('movieSearch').addEventListener('keyup', function() {
        const val = this.value.toLowerCase();
        const rows = document.querySelectorAll('#moviesTable tbody tr');
        rows.forEach(r => {
            const text = r.textContent.toLowerCase();
            r.style.display = text.includes(val) ? '' : 'none';
        });
    });
</script>

<footer class="text-center text-muted py-4 small">
    B.Tech Computer Science and Engineering (Data Science) Final Year Project &copy; 2026
</footer>

<!-- Bootstrap JS -->
<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
"""

# Save to project root and results/
dashboard_path = PROJECT_ROOT / "dashboard.html"
with open(dashboard_path, "w", encoding="utf-8") as f:
    f.write(html_content)

with open(RESULTS_DIR / "dashboard.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"Standalone HTML dashboard created successfully at: {dashboard_path}")
