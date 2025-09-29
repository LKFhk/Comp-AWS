#!/usr/bin/env python3
"""
MarketIQ AI - Business Logic Backend
Provides synchronized data for AI agents, news, and market intelligence
"""

import json
import time
import os
from datetime import datetime, timedelta
from flask import Flask, jsonify

app = Flask(__name__)

# Use environment variable for allowed origins with fallback CORS
allowed_origins = os.getenv('ALLOWED_ORIGINS', 'http://localhost:3000,http://127.0.0.1:3000').split(',')

try:
    from flask_cors import CORS
    CORS(app, origins=allowed_origins)
except ImportError:
    # Fallback CORS implementation
    @app.after_request
    def after_request(response):
        origin = '*'  # For development only
        response.headers.add('Access-Control-Allow-Origin', origin)
        response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
        response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
        return response

# Move static data to module level for better performance
AGENT_MESSAGES = [
    {"agent": "Market Analysis", "avatar": "📊", "text": "🔍 Detecting 23% surge in electronics demand. Initiating cross-agent analysis.", "priority": "high"},
    {"agent": "Risk Assessment", "avatar": "⚡", "text": "⚠️ Market volatility at 12%. Supply chain risk decreased. Green light for expansion.", "priority": "medium"},
    {"agent": "Customer Behavior", "avatar": "👥", "text": "📱 Peak purchasing shifted to mobile (2-4 PM). Conversion rate up 18%.", "priority": "high"},
    {"agent": "Pricing Strategy", "avatar": "💰", "text": "💡 AI recommends 3% price optimization during peak hours. ROI projection: +15%.", "priority": "high"},
    {"agent": "Competitor Analysis", "avatar": "🏢", "text": "🎯 Competitors 48hrs behind our pricing model. Strategic advantage window open.", "priority": "critical"},
    {"agent": "Market Analysis", "avatar": "📊", "text": "✅ Demand sustainability confirmed across Q3-Q4. All systems aligned for execution.", "priority": "high"},
    {"agent": "Risk Assessment", "avatar": "⚡", "text": "🚀 CONSENSUS REACHED: Risk 6%, Confidence 94%. Strategy approved for deployment.", "priority": "critical"}
]

NEWS_ITEMS = [
    {"title": "🚀 HK Electronics Market Hits Record 23% Growth", "source": "Asia Tech Today", "impact": "positive", "urgency": "breaking"},
    {"title": "📈 Consumer Confidence Soars to 18-Month Peak", "source": "HK Economic Times", "impact": "positive", "urgency": "high"},
    {"title": "⚡ Supply Chain AI Reduces Disruptions by 67%", "source": "Logistics Weekly", "impact": "positive", "urgency": "medium"},
    {"title": "🎯 New SME Growth Incentives Announced", "source": "Government Portal", "impact": "neutral", "urgency": "medium"},
    {"title": "⚠️ TechWorld Cuts Prices 5% - Market Response Needed", "source": "Market Intelligence", "impact": "negative", "urgency": "urgent"}
]

AGENT_INSIGHTS = {
    "market": ["Electronics demand surge detected", "Q4 growth trajectory confirmed", "Market expansion opportunity identified"],
    "risk": ["Supply chain risk at 12%", "Market volatility within limits", "Strategic window: 48 hours"],
    "customer": ["Mobile conversion up 18%", "Peak hours: 2-4 PM weekdays", "Behavior pattern shift confirmed"],
    "competitor": ["Pricing advantage window open", "Competitors 48hrs behind", "Strategic positioning optimal"],
    "pricing": ["3% optimization recommended", "ROI projection: +15%", "Peak hour strategy ready"]
}

KPI_BASE = {
    "success_probability": 78.4,
    "revenue_forecast": 2.1,
    "market_confidence": 86,
    "risk_score": "Medium"
}

class DemoState:
    def __init__(self):
        self.start_time = time.time()
        self.current_cycle = 0

demo_state = DemoState()

@app.route('/api/status')
def get_status():
    """Get current demo status and cycle"""
    current_time = time.time()
    elapsed = current_time - demo_state.start_time
    cycle = int(elapsed // 2)  # New cycle every 2 seconds
    
    return jsonify({
        "cycle": cycle,
        "elapsed": elapsed,
        "mode": "demo",
        "timestamp": datetime.now().isoformat()
    })

@app.route('/api/agents/collaboration')
def get_collaboration():
    """Get current agent collaboration messages"""
    cycle = int((time.time() - demo_state.start_time) // 2)
    
    # Return messages up to current cycle
    messages = []
    for i in range(min(cycle + 1, len(AGENT_MESSAGES))):
        msg = AGENT_MESSAGES[i].copy()
        msg["timestamp"] = datetime.now().isoformat()
        msg["cycle"] = i
        messages.append(msg)
    
    return jsonify({"messages": messages})

@app.route('/api/agents/insights')
def get_agent_insights():
    """Get current agent insights synchronized with collaboration"""
    cycle = int((time.time() - demo_state.start_time) // 3)
    
    insights = {}
    for agent, insight_list in AGENT_INSIGHTS.items():
        insight_index = cycle % len(insight_list)
        insights[agent] = insight_list[insight_index]
    
    return jsonify({"insights": insights, "cycle": cycle})

@app.route('/api/market/news')
def get_market_news():
    """Get current market news"""
    cycle = int((time.time() - demo_state.start_time) // 3)
    
    # Return news up to current cycle
    news = []
    for i in range(min(cycle + 1, len(NEWS_ITEMS))):
        item = NEWS_ITEMS[i].copy()
        item["timestamp"] = datetime.now().isoformat()
        item["cycle"] = i
        # Calculate time ago based on cycle
        hours_ago = (len(NEWS_ITEMS) - i) * 2
        item["time_ago"] = f"{hours_ago} hours ago"
        news.append(item)
    
    return jsonify({"news": news})

@app.route('/api/kpis')
def get_kpis():
    """Get current KPI values with realistic variations"""
    cycle = int((time.time() - demo_state.start_time) // 2)
    
    # Add realistic variations based on cycle
    import random
    random.seed(cycle)  # Consistent variations per cycle
    
    kpis = {}
    for key, base_value in KPI_BASE.items():
        if isinstance(base_value, (int, float)):
            variation = (random.random() - 0.5) * 4  # ±2% variation
            kpis[key] = round(base_value + variation, 1)
        else:
            kpis[key] = base_value
    
    return jsonify({"kpis": kpis, "cycle": cycle})

@app.route('/api/charts/trends')
def get_chart_trends():
    """Get chart data with progressive dates"""
    cycle = int((time.time() - demo_state.start_time) // 2)
    
    # Generate progressive dates that advance with each cycle
    base_date = datetime.now() + timedelta(days=cycle)  # Advance by cycle days
    labels = []
    data = []
    
    for i in range(7):
        date = base_date + timedelta(days=i-3)  # Center current date: -3,-2,-1,0,+1,+2,+3
        labels.append(date.strftime("%b %d"))
        # Generate realistic data with trend
        base_value = 72 + (i * 2)
        variation = (hash(f"{cycle}{i}") % 100) / 100 * 4 - 2
        data.append(max(60, min(95, base_value + variation)))
    
    return jsonify({
        "labels": labels,
        "data": data,
        "cycle": cycle
    })

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "service": "MarketIQ Demo Backend",
        "timestamp": datetime.now().isoformat(),
        "uptime": time.time() - demo_state.start_time
    })

if __name__ == '__main__':
    print("🧠 Starting MarketIQ AI Backend...")
    print("📊 AI business logic centralized in backend")
    print("🔄 Fast-forward market simulation active")
    debug_mode = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'
    app.run(host='127.0.0.1', port=5000, debug=debug_mode)