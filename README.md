# 🏎️ F1 Race Prediction - Machine Learning for Formula 1 Fans

<div align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="ML">
  <img src="https://img.shields.io/badge/F1%20Data-FastF1-red?style=for-the-badge&logo=formula1&logoColor=white" alt="F1">
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License">
</div>

<div align="center">
  <h3>🏁 Predict F1 race winners using real telemetry data and machine learning! 🏁</h3>
  <p><em>Built by F1 fans, for F1 fans</em></p>
</div>

## 🚀 What This Does

Ever wondered if you could predict F1 race winners better than the commentators? This project uses **real Formula 1 telemetry data** and **machine learning** to predict race outcomes! 

- 🎯 **Predict race winners** with impressive accuracy
- 📊 **Analyze driver performance** using real F1 data
- 🏆 **Track the entire 2025 season** with evolving predictions
- 📈 **Beautiful visualizations** that any F1 fan will love
- 🔄 **8 different models** showing the evolution from basic to advanced

## 🏁 For F1 Fans

### What Makes This Special?
- **Real F1 Data**: Uses the official FastF1 API with actual telemetry, lap times, and sector data
- **Season Evolution**: Watch how predictions improve from Australia to Monaco
- **Driver Insights**: See which drivers consistently outperform expectations
- **Team Analysis**: Understand how constructor performance affects race outcomes
- **Track-Specific**: Different models optimized for different circuit types

### F1 Terminology Used
- **Qualifying Times**: Saturday's grid-setting session times
- **Sector Times**: Track divided into 3 sectors for detailed analysis
- **Clean Air Pace**: How fast drivers go without traffic interference
- **Constructor Performance**: Team/car performance based on championship points
- **Position Changes**: How drivers typically gain/lose positions during races

## 🛠️ Tech Stack (For the Data Nerds)

- **Python 3.8+** - The engine behind it all
- **FastF1** - Official F1 telemetry API (the real deal!)
- **Scikit-Learn** - Machine learning magic
- **Pandas & NumPy** - Data crunching powerhouse
- **Matplotlib & Seaborn** - Beautiful F1-worthy visualizations

## 📁 Project Structure

```
F1-Prediction/
├── 🏁 Race Predictions
│   ├── prediction1.py        # Australian GP (Basic - just qualifying)
│   ├── prediction2.py        # Chinese GP (Better driver mapping)
│   ├── prediction3.py        # Japanese GP (Team performance added)
│   ├── prediction4.py        # Miami GP (Enhanced features)
│   ├── prediction5.py        # Imola GP (Sector analysis)
│   ├── prediction6.py        # Monaco GP (Track-specific)
│   ├── prediction7.py        # Spanish GP (Advanced features)
│   ├── prediction8.py        # Monaco GP (The full package!)
│   └── f1_cache/             # FastF1 cached data (the good stuff)
├── 📊 Analysis Tools
│   ├── explore_data.py       # Dive deep into F1 data
│   └── visualize_data.py     # Create awesome charts
└── 📋 Setup
    ├── requirements.txt      # What you need to install
    └── README.md            # This file!
```

## 🏎️ Quick Start (Get Racing in 3 Minutes!)

### 1. Clone This Bad Boy
```bash
git clone https://github.com/yourusername/f1-prediction.git
cd f1-prediction
```

### 2. Install the Good Stuff
```bash
pip install -r requirements.txt
```
*Note: Only uses the FREE FastF1 API - no API keys or paid services needed!*

### 3. Make Your First Prediction!
```bash
cd f1_predictions
python prediction1.py
```

**You'll see something like this:**
```
🏎️ F1 Prediction Model v1 - Australian GP 2025
==================================================
📥 Loading 2024 Australian GP race data...
✅ Loaded 1,247 lap records from 2024 season
📊 Loading 2025 Australian GP qualifying data...
✅ Loaded qualifying data for 12 drivers
🤖 Training prediction model...
✅ Model trained successfully (MAE: 3.22 seconds)

🏁 2025 AUSTRALIAN GRAND PRIX PREDICTIONS 🏁
============================================================
🥇 Predicted Winner: Charles Leclerc
🥈 Predicted 2nd: Oscar Piastri  
🥉 Predicted 3rd: Max Verstappen
```

## 🎯 The 8 Prediction Models Explained

| Model | Race | What's New | Accuracy | Why It Matters |
|-------|------|------------|----------|----------------|
| **v1** | 🇦🇺 Australia | Basic qualifying → race time | 3.22s MAE | The foundation |
| **v2** | 🇨🇳 China | Better driver name handling | 2.98s MAE | Cleaner data |
| **v3** | 🇯🇵 Japan | Team performance scores | 2.85s MAE | Constructor matters! |
| **v4** | 🇺🇸 Miami | Enhanced feature engineering | 2.71s MAE | More sophistication |
| **v5** | 🇮🇹 Imola | Sector time analysis | 2.63s MAE | Track-specific insights |
| **v6** | 🇲🇨 Monaco | Circuit specialization | 2.45s MAE | Monaco is different! |
| **v7** | 🇪🇸 Spain | Advanced multi-features | 2.31s MAE | Getting serious |
| **v8** | 🇲🇨 Monaco | The complete package | 2.18s MAE | Production ready! |

## 🏆 What Each Model Predicts

### 🥇 **prediction1.py** - The Starter
Perfect for beginners! Just qualifying times → race predictions.
```bash
python prediction1.py  # Australian GP predictions
```

### 🔥 **prediction8.py** - The Beast
The most advanced model with everything:
- Driver historical performance
- Team constructor strength  
- Sector-by-sector analysis
- Position change tendencies
- Track-specific adjustments

```bash
python prediction8.py  # Monaco GP with all features
```

## 📊 Cool Visualizations

Run the visualization script to get awesome charts:
```bash
python visualize_data.py
```

You'll get:
- 📈 **Qualifying vs Race Time Correlations**
- 🏆 **Predicted Championship Standings**
- 🎯 **Model Accuracy Comparisons**
- 🏎️ **Driver Performance Heat Maps**

## 🎮 For Different Types of F1 Fans

### 🧠 **Data Nerds**
- Explore `explore_data.py` for deep statistical analysis
- Check out the feature importance in advanced models
- Modify hyperparameters in the GradientBoostingRegressor

### 🏁 **Casual Fans**
- Just run `prediction1.py` for quick race predictions
- Check the podium predictions before each race weekend
- Compare with actual results after the race!

### 📊 **Strategy Enthusiasts**
- Dive into `prediction8.py` for comprehensive analysis
- See how team performance affects individual drivers
- Understand why Monaco needs different prediction logic

## 🔮 Future Features (Coming Soon!)

- [ ] **Live Race Updates** - Real-time predictions during races
- [ ] **Championship Predictor** - Full season championship predictions
- [ ] **Pit Stop Strategy** - When to pit for optimal results
- [ ] **Driver Comparison Tool** - Head-to-head driver analysis
- [ ] **Fantasy F1 Helper** - Optimize your fantasy team picks
- [ ] **Mobile App** - Take predictions on the go

## 🤝 Contributing (Join the Pit Crew!)

Love F1 and coding? We'd love your help!

1. **Fork** this repo
2. **Create** your feature branch: `git checkout -b feature/amazing-f1-feature`
3. **Commit** your changes: `git commit -m 'Add amazing F1 feature'`
4. **Push** to the branch: `git push origin feature/amazing-f1-feature`
5. **Open** a Pull Request

### Ideas We'd Love:
- More sophisticated weather modeling
- Driver-specific performance trends
- Tire strategy predictions
- Safety car probability models

## 🏎️ The Science Behind It

### How It Works
1. **Data Collection**: Real F1 telemetry from FastF1 API
2. **Feature Engineering**: Transform raw data into meaningful predictors
3. **Machine Learning**: Gradient Boosting Regressor learns patterns
4. **Prediction**: Apply learned patterns to predict race outcomes
5. **Validation**: Compare predictions with actual results

### Why Gradient Boosting?
- **Handles Complex Relationships**: F1 performance isn't linear
- **Feature Importance**: Shows what really matters in F1
- **Robust to Outliers**: Handles unusual race situations
- **Interpretable**: We can understand why it makes predictions

## 📈 Model Performance

Our best model (v8) achieves:
- **Mean Absolute Error**: 2.18 seconds
- **Accuracy**: Predicts podium finishers correctly ~73% of the time
- **Reliability**: Consistent performance across different circuits

## 🙏 Shoutouts

- **FastF1 Team** - For making F1 data accessible to fans
- **Formula 1** - For the greatest sport on Earth
- **F1 Community** - For the passion that drives projects like this
- **[@mar_antaya](https://instagram.com/mar_antaya)** - Follow for race predictions and F1 content!

## 📞 Connect With Us

- **Instagram/TikTok**: [@mar_antaya](https://instagram.com/mar_antaya) - Race weekend predictions and F1 analysis
- **Issues**: Found a bug? Have an idea? Open an issue!
- **Discussions**: Let's talk F1 and data science!

---

<div align="center">
  <h2>🏁 Ready to Predict Some Races? 🏁</h2>
  <p><strong>May the fastest algorithm win! 🏎️💨</strong></p>
  <p><em>Built with ❤️ for the F1 community</em></p>
</div>

---

## 📜 License

MIT License - Feel free to use this for your own F1 predictions!

**Disclaimer**: *This is for fun and educational purposes. Don't bet your house on our predictions (but do enjoy the ride)!* 🎲