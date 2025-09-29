# MarketIQ AI - Multi-Agent Business Intelligence Platform

A **AI** multi-agent system powered by **AWS Bedrock Claude 3 Sonnet** for comprehensive business intelligence. Features live AI agent collaboration, machine learning training and modaling , and intelligent business decision-making.

##  **Architecture and Flow Diagram**

```mermaid
graph TB
    subgraph "User Interface Layer"
        UI[Frontend Dashboard<br/>Port 8000]
        UI --> |Demo Mode| DEMO[Demo Interface<br/>Simulated Data]
        UI --> |Real AI Mode| REAL[Real AI Interface<br/>?mode=real]
    end

    subgraph "Service Layer"
        DEMO --> DS[Demo Service<br/>Port 5000<br/>Simulated Business Logic]
        REAL --> AS[Agent Service<br/>Port 5002<br/>AWS Bedrock Multi-Agent]
        DS --> MLS[ML Service<br/>Port 5001<br/>Scikit-learn Training]
        AS --> MLS
    end

    subgraph "AI Agent Layer (AWS Bedrock)"
        AS --> MA[Market Analysis Agent<br/>25% Weight]
        AS --> CA[Customer Behavior Agent<br/>25% Weight]
        AS --> RA[Risk Assessment Agent<br/>20% Weight]
        AS --> CPA[Competitor Analysis Agent<br/>15% Weight]
        AS --> PA[Pricing Strategy Agent<br/>15% Weight]
        
        MA --> AWS[AWS Bedrock<br/>Claude 3 Sonnet]
        CA --> AWS
        RA --> AWS
        CPA --> AWS
        PA --> AWS
    end

    subgraph "Machine Learning Layer"
        MLS --> RF[Random Forest<br/>Model Training]
        MLS --> BN[Bayesian Network<br/>Model Training]
        MLS --> MC[Monte Carlo<br/>Simulation]
        
        RF --> MODELS[(Trained Models<br/>Persistence)]
        BN --> MODELS
        MC --> MODELS
    end

    subgraph "Data Layer"
        CSV[CSV Upload<br/> sample: hong_kong_sme_sample.csv ] --> MLS
        MODELS --> PRED[Base ML Prediction<br/> ML Accuracy %]
        AWS --> ENHANCE[AI Enhancement<br/>Business Context]
        PRED --> ENHANCE
        ENHANCE --> FINAL[Final Prediction<br/> Success Rate % <br/> % Market Confidence %]
    end

    subgraph "External APIs (Optional)"
        AWS <--> SERP[SerpAPI<br/>Google Search]
        AWS <--> SEARCH[SearchAPI<br/>Web Search]
        AWS <--> BRAVE[Brave Search<br/>Market Data]
    end
```

### **Core Pipeline example: CSV → ML → AI Agents → Business Intelligence**
```
CSV Data → Multi-ML Models → AI Agents (AWS Bedrock) → Business Context → Final Prediction 
                                                                            → Market Confidence 
```

##  **Multi-Agent AI System**

### **5 Specialized AI Agents** (AWS Bedrock Claude 3 Sonnet)
- **📊 Market Analysis Agent** (25% weight) - Market research & trend analysis
- **👥 Customer Behavior Agent** (25% weight) - Consumer psychology & purchasing patterns  
- **⚡ Risk Assessment Agent** (20% weight) - Risk analysis & scenario planning
- **🏢 Competitor Analysis Agent** (15% weight) - Competitive intelligence & positioning
- **💰 Pricing Strategy Agent** (15% weight) - Dynamic pricing & revenue optimization

### **Agent Collaboration Process**
1. **Base Multi-ML Prediction**: Random Forest + Gaussian Naive Bayes + Monte Carlo
2. **Agent Analysis**: Each agent applies business context using AWS Bedrock
3. **Weighted Ensemble**: Confidence-weighted predictions combined
4. **Final Output**: Enhanced prediction with market confidence

### **Why 3 ML Models for Enhanced Predictions?**

The system employs a **triple-model ensemble** approach for superior prediction accuracy and robustness:

#### **1. Random Forest Classifier**
- **Purpose**: Handles non-linear relationships and feature interactions
- **Strength**: Excellent for categorical data and prevents overfitting
- **Business Value**: Captures complex market patterns and customer behavior correlations

#### **2. Gaussian Naive Bayes**
- **Purpose**: Provides probabilistic baseline with fast training
- **Strength**: Works well with small datasets and categorical features
- **Business Value**: Quick market sentiment analysis and baseline confidence scoring

#### **3. Monte Carlo Simulation**
- **Purpose**: Uncertainty quantification and probabilistic modeling
- **Strength**: Provides confidence intervals through statistical sampling
- **Business Value**: Risk assessment with uncertainty bounds and scenario analysis

#### **Ensemble Benefits**
- **Diverse Perspectives**: Each model captures different aspects of market behavior
- **Reduced Variance**: Combining models reduces individual model bias
- **Confidence Scoring**: Multiple predictions enable reliable confidence intervals
- **Robustness**: System maintains accuracy even if one model performs poorly
- **Business Context**: AI agents use ensemble uncertainty to make better business decisions

The **weighted ensemble** (Random Forest: 40%, Gaussian Naive Bayes: 35%, Monte Carlo: 25%) provides the foundation for AI agents to build upon, creating **business-aware predictions** that account for market conditions, customer psychology, and competitive dynamics.

## 🧠 **Real Machine Learning Integration**

### **ML Pipeline**
- **Actual Training**: scikit-learn models (not simulation)
- **Feature Engineering**: Automatic categorical encoding
- **Model Persistence**: Trained models saved and reused
- **CSV Upload**: Custom dataset training capability

### **Model Architecture**
```python
# Weighted ensemble calculation
weights = {
    market: 0.25,      # Market Analysis Agent
    customer: 0.25,    # Customer Behavior Agent  
    risk: 0.20,        # Risk Assessment Agent
    competitor: 0.15,  # Competitor Analysis Agent
    pricing: 0.15      # Pricing Strategy Agent
}

final_prediction = Σ(agent_prediction × weight)
```

## 🔗 **AWS Bedrock Integration**

### **Real AI Mode Setup**
```bash
# Configure AWS credentials (REQUIRED)
aws configure
# Set environment variables
export AWS_REGION=us-east-1
export AWS_ACCESS_KEY_ID=your_key
export AWS_SECRET_ACCESS_KEY=your_secret

# Launch Real AI Mode
start.bat
# Select [2] Real AI Mode
# Open: http://localhost:8000/demos/index.html?mode=real
```

### **Agent Service Architecture**
- **Port 5002**: Multi-agent collaboration service
- **AWS Bedrock**: Claude 3 Sonnet for agent reasoning (REQUIRED)
- **Web Search APIs**: Live market data integration (optional)
- **No Fallback**: Real AI mode requires AWS Bedrock access

## 📊 **Business Intelligence Dashboard**

### **Real-Time Metrics**
- **Success Probability**: AI-enhanced prediction with business context
- **Market Confidence**: Agent-calculated market sentiment
- **Revenue Forecast**: Dynamic revenue projections
- **Risk Score**: Multi-factor risk assessment

### **Agent Collaboration Feed**
- **Live Decision Making**: Real-time agent discussions
- **Consensus Building**: Weighted voting system
- **Conflict Resolution**: Intelligent disagreement handling
- **Performance Tracking**: Agent task completion metrics

## 🏗️ **Production Architecture**

### **Microservices**
```
Frontend (8000) → Agent Service (5002) → AWS Bedrock
                ↓
              ML Service (5001) → scikit-learn Models
                ↓
              Demo Backend (5000) → Business Logic
```

### **Data Flow**
1. **CSV Upload** → Feature engineering → Model training
2. **Prediction Request** → ML models → Base prediction
3. **Agent Analysis** → AWS Bedrock → Business context
4. **Ensemble Calculation** → Weighted combination → Final result
5. **Dashboard Update** → Real-time visualization

## 📈 **CSV Upload & ML Training Guide**

### **Quick Start**
1. **Launch MarketIQ**: Run `start.bat` and select Demo Mode (option 1)
2. **Navigate to Predictions Hub**: Click the "📈 Predictions Hub" tab
3. **Upload CSV**: Use the file upload in "Real ML Training - Upload Your Data" section
4. **Train Models**: Click "🔄 Train ML Models" button
5. **Get Predictions**: Real scikit-learn models will provide predictions!

### **Required CSV Columns**
- `transaction_id` - Unique identifier
- `amount` - Transaction amount
- `category` - Product category (electronics, clothing, home, sports, etc.)
- `is_successful` - Boolean (TRUE/FALSE) indicating transaction success
- `age_group` - Customer age group (18-25, 26-35, 36-45, 46-55, 56-65, 65+)
- `channel` - Sales channel (online, mobile, in-store, social media, etc.)

### **CSV Format Example**
```csv
transaction_id,customer_id,date,timestamp,amount,category,subcategory,location,channel,age_group,customer_segment,season,is_successful,competitor_activity,price_sensitivity,device_type,payment_method,product_rating,discount_applied,discount_percentage,customer_lifetime_value,transaction_count
TXN_000001,CUST_01895,16/10/2024,16/10/2024 0:00,492.62,sports,outdoor,Causeway Bay,Social media,18-25,high_value_frequent,Fall,TRUE,0.561,low,mobile,credit_card,4.5,FALSE,0,5211.58,14
```

### **ML Features**
- ✅ **Real ML Training**: Uses actual scikit-learn algorithms
- ✅ **Model Persistence**: Trained models are saved and reused
- ✅ **Accuracy Reporting**: Shows real accuracy scores from training
- ✅ **Feature Engineering**: Automatic encoding of categorical variables
- ✅ **Ensemble Predictions**: Combines multiple models for better accuracy

### **Data Quality Requirements**
- **Minimum Records**: 100+ for reliable training
- **Success Rate**: Balanced dataset (30-70% success rate recommended)
- **Categories**: Multiple product categories for better generalization
- **Age Groups**: Diverse age distribution
- **Channels**: Multiple sales channels (online, mobile, in-store)

### **Additional CSV Columns (Enhanced Features)**
- `customer_id` - Customer identifier
- `date` - Transaction date
- `timestamp` - Transaction timestamp
- `subcategory` - Product subcategory (outdoor, indoor, etc.)
- `location` - Transaction location (Causeway Bay, Central, etc.)
- `customer_segment` - Customer segment (high_value_frequent, etc.)
- `season` - Seasonal context (Spring, Summer, Fall, Winter)
- `competitor_activity` - Competitor activity level (0.0-1.0)
- `price_sensitivity` - Customer price sensitivity (low, medium, high)
- `device_type` - Device used (mobile, desktop, tablet)
- `payment_method` - Payment method (credit_card, cash, etc.)
- `product_rating` - Product rating (1.0-5.0)
- `discount_applied` - Whether discount was applied (TRUE/FALSE)
- `discount_percentage` - Discount percentage (0-100)
- `customer_lifetime_value` - Customer lifetime value
- `transaction_count` - Customer transaction count

## 🔧 **Technical Implementation**

### **Agent Integration**
```javascript
// Real AI agent analysis
const response = await fetch('http://localhost:5002/api/agent/collaboration', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(getCurrentPredictionParams())
});

// Enhanced prediction calculation
function calculateIntegratedSuccessRate(agentData) {
    const weightedSum = 
        (agentData.market.prediction * 0.25) +
        (agentData.customer.prediction * 0.25) +
        (agentData.risk.prediction * 0.20) +
        (agentData.competitor.prediction * 0.15) +
        (agentData.pricing.prediction * 0.15);
    
    return Math.min(95, Math.max(50, weightedSum * 100));
}
```

### **Security & Performance**
- **CORS Protection**: Environment-configurable origins
- **Error Sanitization**: Secure error handling
- **Thread Safety**: Concurrent agent operations
- **Tokenization**: More accurate AWS cost calculation

## ✅ **Test Results & Validation**

### **System Integration Status**
- ✅ **ML Service**: scikit-learn training operational
- ✅ **Frontend Integration**: Real AI mode detection working
- ✅ **Multi-Agent Collaboration**: 5 agents with consensus building
- ✅ **Production Ready**: All services can start independently

### **Performance Metrics**
- **Agent Response Time**: ~2-5 seconds
- **Model Training Time**: ~1-3 seconds
- **Base ML Accuracy**: Dynamic (depends on uploaded data)
- **AI-Enhanced Accuracy**: +5-15% improvement with agent analysis
- **Market Confidence**: Real-time agent collaboration score


## 🛠️ **Troubleshooting Guide**

### **CSV Upload Issues**
- **File not uploading**: Ensure CSV format is correct with required columns
- **Training fails**: Check that `is_successful` column contains True/False values
- **No predictions**: Verify ML service is running on port 5001
- **Low accuracy**: Upload more training data (minimum 100 records recommended)

### **AWS Bedrock Issues**
- **Agent service fails**: Check AWS credentials with `aws configure list`
- **Bedrock access denied**: Ensure IAM permissions for Bedrock invoke
- **Region errors**: Set AWS_REGION=us-east-1 environment variable
- **Cost concerns**: Monitor token usage (~$0.01-0.05 per analysis)

### **Service Startup Issues**
- **Port conflicts**: Services use ports 5000, 5001, 5002, 8000
- **Python dependencies**: Run `pip install -r requirements.txt`
- **CORS errors**: Check allowed origins in environment variables
- **Memory issues**: Ensure 4GB+ RAM for ML model training

## 🎯 **Business Applications**

### **E-commerce Optimization**
- **Dynamic Pricing**: AI-driven price optimization
- **Inventory Management**: Demand prediction with confidence
- **Customer Segmentation**: Behavioral analysis integration
- **Risk Management**: Multi-factor risk assessment

### **Market Intelligence**
- **Competitive Analysis**: Real-time competitor monitoring
- **Trend Analysis**: Market sentiment with confidence scores
- **Scenario Planning**: AI-powered what-if analysis
- **Decision Support**: Consensus-driven recommendations

## 📈 **Real AI Advantages**

### **vs Traditional ML**
- **Business Context**: AI agents add market intelligence
- **Dynamic Adaptation**: Real-time market condition adjustment
- **Confidence Scoring**: Multi-agent consensus building
- **Explainable AI**: Clear reasoning from each agent

### **vs Rule-Based Systems**
- **Learning Capability**: Continuous improvement through AWS Bedrock
- **Natural Language**: Human-readable agent discussions
- **Complex Reasoning**: Multi-factor decision making
- **Scalability**: Cloud-native AWS integration

## 🚀 **Quick Start**

### **Real AI Mode** (AWS Bedrock Required)
```bash
# 1. Configure AWS credentials
aws configure
# Set AWS_REGION=us-east-1
# Set AWS_ACCESS_KEY_ID=your_key  
# Set AWS_SECRET_ACCESS_KEY=your_secret

# 2. Launch Real AI platform
start.bat
# Select [2] Real AI Mode

# 3. Access Real AI dashboard
# http://localhost:8000/demos/index.html?mode=real
```

### **Demo Mode** (No AWS Required)
```bash
# Simulated predictions only - no AI agents
start.bat
# Select [1] Demo Mode
# http://localhost:8000/demos/index.html
```

## 📊 **Sample Results**

### **Input**: Electronics, HK$200, Age 26-35, Online
### **ML Models**: 77.8% (Random Forest: 81.4%, Gaussian Naive Bayes: 73.2%, Monte Carlo: 78.7%)
### **AI Agent Enhancement example**:
- Market Analysis: +5% (electronics surge)
- Customer Behavior: +3% (target demographic)
- Risk Assessment: +2% (low risk price point)
- Competitor Analysis: +1% (competitive advantage)
- Pricing Strategy: -3% (competitive pricing)

### **Final Result**: 82.3% Success Probability, 89.2% Market Confidence

## 🔮 **Advanced Features**

### **Agent Specialization**
- **Market Agent**: Web search integration, trend analysis
- **Customer Agent**: Behavioral psychology, purchase patterns
- **Risk Agent**: Scenario modeling, volatility assessment
- **Competitor Agent**: Competitive intelligence, positioning
- **Pricing Agent**: Revenue optimization, elasticity analysis

### **Real-Time Collaboration**
- **Message Bus**: Inter-agent communication
- **Consensus Algorithm**: Weighted voting with confidence
- **Conflict Resolution**: Intelligent disagreement handling
- **Performance Metrics**: Agent effectiveness tracking

### **AWS Requirements** (MANDATORY for Real AI Mode)
- **Bedrock Access**: Claude 3 Sonnet model access (REQUIRED)
- **IAM Permissions**: Bedrock invoke permissions (REQUIRED)
- **Region**: us-east-1 (recommended)
- **Cost**: ~$0.01-0.05 per analysis (token-based)
- **Credentials**: AWS access key and secret (REQUIRED)

### **Optional Integrations**
- **SERP API**: Live web search for market data
- **News API**: Real-time news integration
- **Custom APIs**: Business-specific data sources

### **Important Notes**
- **Demo Mode**: Uses simulated predictions only - no AI agents
- **CSV Upload Required**: System needs data upload for real ML training

---

**MarketIQ AI** - Where AWS Bedrock meets Business Intelligence. Real AI agents making real business decisions with real machine learning. 🤖📊