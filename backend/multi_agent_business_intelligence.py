#!/usr/bin/env python3
"""
Multi-Agent Business Intelligence System with AWS Bedrock and Web Search
========================================================================

This script implements a sophisticated multi-agent system with 5 specialized agents:
1. Market Analysis Agent - Market Research & Competitor Analysis
2. Competitor Analysis Agent - Competitive Intelligence & Positioning
3. Pricing Strategy Agent - Dynamic Pricing & Revenue Optimization
4. Risk Assessment Agent - Risk Analysis & Scenario Planning
5. Customer Behavior Agent - Consumer Psychology & Purchasing Patterns

Each agent uses AWS Bedrock for reasoning and multiple web search APIs for real-time data.
Agents communicate through a centralized message bus with supervisor coordination.
"""

import asyncio
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Any, Union, Callable
from abc import ABC, abstractmethod
import threading
import queue
from concurrent.futures import ThreadPoolExecutor, as_completed

# AWS and web search imports
import boto3
import requests
from botocore.exceptions import ClientError

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration constants
AWS_REGION = os.getenv('AWS_REGION', 'us-east-1')
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
SERPAPI_KEY = os.getenv('SERPAPI_API_KEY')
SEARCHAPI_KEY = os.getenv('SEARCHAPI_API_KEY')
BRAVE_API_KEY = os.getenv('BRAVE_API_KEY')

# Message types for agent communication
class MessageType(Enum):
    REQUEST = "request"
    RESPONSE = "response"
    NOTIFICATION = "notification"
    COMMAND = "command"
    QUERY = "query"
    HANDOFF = "handoff"
    RESULT = "result"

@dataclass
class Message:
    """Represents a message passed between agents"""
    id: str
    sender: str
    recipient: str
    message_type: MessageType
    content: Dict[str, Any]
    timestamp: datetime = field(default_factory=datetime.now)
    priority: int = 1  # 1-10, 10 being highest
    requires_response: bool = False
    response_timeout: int = 30  # seconds
    metadata: Dict[str, Any] = field(default_factory=dict)

class AgentStatus(Enum):
    IDLE = "idle"
    WORKING = "working"
    WAITING = "waiting"
    ERROR = "error"
    OFFLINE = "offline"

@dataclass
class AgentCapability:
    """Defines what an agent can do"""
    name: str
    description: str
    input_types: List[str]
    output_types: List[str]
    required_tools: List[str] = field(default_factory=list)

class WebSearchAPI(ABC):
    """Abstract base class for web search APIs"""

    @abstractmethod
    def search(self, query: str, **kwargs) -> Dict[str, Any]:
        pass

class SerpAPI(WebSearchAPI):
    """SerpAPI implementation for Google search"""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://serpapi.com/search"

    def search(self, query: str, **kwargs) -> Dict[str, Any]:
        try:
            params = {
                'q': query,
                'api_key': self.api_key,
                'engine': kwargs.get('engine', 'google'),
                'num': kwargs.get('num', 10),
                'location': kwargs.get('location', 'United States'),
                'hl': kwargs.get('hl', 'en'),
                'gl': kwargs.get('gl', 'us')
            }

            response = requests.get(self.base_url, params=params, timeout=30)
            response.raise_for_status()

            data = response.json()
            return {
                'success': True,
                'results': data.get('organic_results', []),
                'knowledge_graph': data.get('knowledge_graph', {}),
                'related_searches': data.get('related_searches', []),
                'source': 'serpapi'
            }
        except Exception as e:
            logger.error(f"SerpAPI search failed: {str(e)}")
            return {'success': False, 'error': str(e), 'source': 'serpapi'}

class SearchAPI(WebSearchAPI):
    """SearchAPI implementation"""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://www.searchapi.io/api/v1/search"

    def search(self, query: str, **kwargs) -> Dict[str, Any]:
        try:
            params = {
                'engine': kwargs.get('engine', 'google'),
                'q': query,
                'api_key': self.api_key,
                'num': kwargs.get('num', 10)
            }

            response = requests.get(self.base_url, params=params, timeout=30)
            response.raise_for_status()

            data = response.json()
            return {
                'success': True,
                'results': data.get('organic_results', []),
                'source': 'searchapi'
            }
        except Exception as e:
            logger.error(f"SearchAPI search failed: {str(e)}")
            return {'success': False, 'error': str(e), 'source': 'searchapi'}

class BraveSearchAPI(WebSearchAPI):
    """Brave Search API implementation"""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.search.brave.com/res/v1/web/search"

    def search(self, query: str, **kwargs) -> Dict[str, Any]:
        try:
            headers = {
                'Accept': 'application/json',
                'Accept-Encoding': 'gzip',
                'X-Subscription-Token': self.api_key
            }

            params = {
                'q': query,
                'count': kwargs.get('count', 10),
                'country': kwargs.get('country', 'us'),
                'search_lang': kwargs.get('search_lang', 'en')
            }

            response = requests.get(self.base_url, headers=headers, params=params, timeout=30)
            response.raise_for_status()

            data = response.json()
            return {
                'success': True,
                'results': data.get('web', {}).get('results', []),
                'source': 'brave'
            }
        except Exception as e:
            logger.error(f"Brave Search API failed: {str(e)}")
            return {'success': False, 'error': str(e), 'source': 'brave'}

class WebSearchManager:
    """Manages multiple web search APIs with fallback"""

    def __init__(self):
        self.apis = []

        if SERPAPI_KEY:
            self.apis.append(SerpAPI(SERPAPI_KEY))
            logger.info("SerpAPI initialized")

        if SEARCHAPI_KEY:
            self.apis.append(SearchAPI(SEARCHAPI_KEY))
            logger.info("SearchAPI initialized")

        if BRAVE_API_KEY:
            self.apis.append(BraveSearchAPI(BRAVE_API_KEY))
            logger.info("Brave Search API initialized")

    def search(self, query: str, **kwargs) -> Dict[str, Any]:
        """Perform search with fallback across APIs"""
        for api in self.apis:
            try:
                result = api.search(query, **kwargs)
                if result.get('success', False):
                    return result
            except Exception as e:
                logger.warning(f"API {type(api).__name__} failed: {str(e)}")
                continue

        return {'success': False, 'error': 'All search APIs failed', 'results': []}

class BedrockClient:
    """AWS Bedrock client wrapper"""

    def __init__(self, region: str = AWS_REGION):
        try:
            self.bedrock_runtime = boto3.client(
                service_name='bedrock-runtime',
                region_name=region
            )
            logger.info(f"Bedrock client initialized in region: {region}")
        except Exception as e:
            logger.error(f"Failed to initialize Bedrock client: {str(e)}")
            self.bedrock_runtime = None

    def invoke_model(self, model_id: str, prompt: str, **kwargs) -> Dict[str, Any]:
        """Invoke a Bedrock model"""
        if not self.bedrock_runtime:
            return {'success': False, 'error': 'Bedrock client not available'}

        try:
            # Prepare request body based on model type
            if 'anthropic' in model_id.lower():
                body = {
                    'messages': [{'role': 'user', 'content': prompt}],
                    'max_tokens': kwargs.get('max_tokens', 1000),
                    'temperature': kwargs.get('temperature', 0.7),
                    'top_p': kwargs.get('top_p', 0.9)
                }
            elif 'amazon' in model_id.lower():
                body = {
                    'inputText': prompt,
                    'textGenerationConfig': {
                        'maxTokenCount': kwargs.get('max_tokens', 1000),
                        'temperature': kwargs.get('temperature', 0.7),
                        'topP': kwargs.get('top_p', 0.9)
                    }
                }
            else:
                # Generic format
                body = {
                    'prompt': prompt,
                    'max_tokens': kwargs.get('max_tokens', 1000),
                    'temperature': kwargs.get('temperature', 0.7)
                }

            response = self.bedrock_runtime.invoke_model(
                modelId=model_id,
                contentType='application/json',
                accept='application/json',
                body=json.dumps(body)
            )

            response_body = json.loads(response['body'].read())

            # Extract text based on model type
            if 'anthropic' in model_id.lower():
                text = response_body.get('content', [{}])[0].get('text', '')
            elif 'amazon' in model_id.lower():
                text = response_body.get('results', [{}])[0].get('outputText', '')
            else:
                text = response_body.get('generation', '')

            return {
                'success': True,
                'text': text,
                'usage': response_body.get('usage', {}),
                'model_id': model_id
            }

        except Exception as e:
            logger.error(f"Bedrock model invocation failed: {str(e)}")
            return {'success': False, 'error': str(e)}

class MessageBus:
    """Central message bus for agent communication"""

    def __init__(self):
        self.message_queue = queue.PriorityQueue()
        self.subscribers: Dict[str, List[Callable]] = {}
        self.message_history: List[Message] = []
        self.active_conversations: Dict[str, List[Message]] = {}
        self._running = False
        self._thread = None
        self.lock = threading.Lock()

    def start(self):
        """Start the message bus"""
        self._running = True
        self._thread = threading.Thread(target=self._process_messages, daemon=True)
        self._thread.start()
        logger.info("Message bus started")

    def stop(self):
        """Stop the message bus"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        logger.info("Message bus stopped")

    def subscribe(self, agent_id: str, callback: Callable):
        """Subscribe an agent to receive messages"""
        with self.lock:
            if agent_id not in self.subscribers:
                self.subscribers[agent_id] = []
            self.subscribers[agent_id].append(callback)

    def send_message(self, message: Message):
        """Send a message through the bus"""
        with self.lock:
            self.message_history.append(message)
            # Priority queue uses tuple (priority, timestamp, message)
            # Lower priority number = higher priority
            priority = 10 - message.priority  # Invert for queue
            self.message_queue.put((priority, time.time(), message))

    def broadcast(self, sender: str, content: Dict[str, Any], message_type: MessageType = MessageType.NOTIFICATION):
        """Broadcast a message to all subscribers"""
        message = Message(
            id=str(uuid.uuid4()),
            sender=sender,
            recipient="*",
            message_type=message_type,
            content=content
        )
        self.send_message(message)

    def _process_messages(self):
        """Process messages in the queue"""
        while self._running:
            try:
                # Get message with timeout
                _, _, message = self.message_queue.get(timeout=1)

                # Track conversation
                conv_id = f"{message.sender}-{message.recipient}"
                if conv_id not in self.active_conversations:
                    self.active_conversations[conv_id] = []
                self.active_conversations[conv_id].append(message)

                # Deliver message
                self._deliver_message(message)

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error processing message: {str(e)}")

    def _deliver_message(self, message: Message):
        """Deliver message to recipients"""
        with self.lock:
            if message.recipient == "*":
                # Broadcast to all except sender
                for agent_id, callbacks in self.subscribers.items():
                    if agent_id != message.sender:
                        for callback in callbacks:
                            try:
                                callback(message)
                            except Exception as e:
                                logger.error(f"Error delivering message to {agent_id}: {str(e)}")
            else:
                # Direct message
                callbacks = self.subscribers.get(message.recipient, [])
                for callback in callbacks:
                    try:
                        callback(message)
                    except Exception as e:
                        logger.error(f"Error delivering message to {message.recipient}: {str(e)}")

class BaseAgent(ABC):
    """Base class for all agents"""

    def __init__(self, 
                 agent_id: str, 
                 name: str, 
                 description: str,
                 capabilities: List[AgentCapability],
                 bedrock_client: BedrockClient,
                 search_manager: WebSearchManager,
                 message_bus: MessageBus,
                 model_id: str = "anthropic.claude-3-sonnet-20240229-v1:0"):

        self.agent_id = agent_id
        self.name = name
        self.description = description
        self.capabilities = capabilities
        self.bedrock_client = bedrock_client
        self.search_manager = search_manager
        self.message_bus = message_bus
        self.model_id = model_id

        self.status = AgentStatus.IDLE
        self.message_queue = queue.Queue()
        self.context_memory: List[Dict] = []
        self.active_tasks: Dict[str, Dict] = {}
        self.performance_metrics = {
            'tasks_completed': 0,
            'tasks_failed': 0,
            'avg_response_time': 0,
            'search_queries_made': 0
        }

        # Subscribe to message bus
        self.message_bus.subscribe(self.agent_id, self._receive_message)

        logger.info(f"Agent {self.name} ({self.agent_id}) initialized")

    def _receive_message(self, message: Message):
        """Receive and queue message"""
        self.message_queue.put(message)

    def _send_message(self, recipient: str, content: Dict[str, Any], 
                     message_type: MessageType = MessageType.REQUEST,
                     priority: int = 5) -> str:
        """Send message to another agent"""
        message = Message(
            id=str(uuid.uuid4()),
            sender=self.agent_id,
            recipient=recipient,
            message_type=message_type,
            content=content,
            priority=priority
        )
        self.message_bus.send_message(message)
        return message.id

    def _web_search(self, query: str, **kwargs) -> Dict[str, Any]:
        """Perform web search"""
        self.performance_metrics['search_queries_made'] += 1
        return self.search_manager.search(query, **kwargs)

    def _invoke_llm(self, prompt: str, **kwargs) -> Dict[str, Any]:
        """Invoke LLM through Bedrock"""
        return self.bedrock_client.invoke_model(self.model_id, prompt, **kwargs)

    def _add_to_context(self, entry: Dict[str, Any]):
        """Add entry to context memory"""
        entry['timestamp'] = datetime.now().isoformat()
        self.context_memory.append(entry)
        # Keep only last 50 entries
        if len(self.context_memory) > 50:
            self.context_memory = self.context_memory[-50:]

    @abstractmethod
    def process_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Process a specific request"""
        pass

    def start(self):
        """Start the agent"""
        self.status = AgentStatus.IDLE
        logger.info(f"Agent {self.name} started")

    def stop(self):
        """Stop the agent"""
        self.status = AgentStatus.OFFLINE
        logger.info(f"Agent {self.name} stopped")

class MarketAnalysisAgent(BaseAgent):
    """Market Analysis Agent - Market Research & Competitor Analysis"""

    def __init__(self, bedrock_client: BedrockClient, search_manager: WebSearchManager, message_bus: MessageBus):
        capabilities = [
            AgentCapability(
                name="market_research",
                description="Conduct comprehensive market research and analysis",
                input_types=["market_query", "industry_name", "geographic_region"],
                output_types=["market_report", "trend_analysis", "market_size_data"]
            ),
            AgentCapability(
                name="trend_analysis",
                description="Analyze market trends and forecast future developments",
                input_types=["time_series_data", "market_indicators"],
                output_types=["trend_report", "forecast_data"]
            )
        ]

        super().__init__(
            agent_id="market_analysis_agent",
            name="Market Analysis Agent",
            description="Specializes in market research, trend analysis, and competitive landscape assessment",
            capabilities=capabilities,
            bedrock_client=bedrock_client,
            search_manager=search_manager,
            message_bus=message_bus
        )

    def process_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Process market analysis requests"""
        start_time = time.time()
        self.status = AgentStatus.WORKING

        try:
            request_type = request.get('type', '')
            query = request.get('query', '')
            industry = request.get('industry', '')
            region = request.get('region', 'global')

            if request_type == 'market_research':
                result = self._conduct_market_research(query, industry, region)
            elif request_type == 'trend_analysis':
                result = self._analyze_trends(query, industry)
            elif request_type == 'competitor_landscape':
                result = self._analyze_competitor_landscape(query, industry)
            else:
                result = {'success': False, 'error': 'Unknown request type'}

            self.performance_metrics['tasks_completed'] += 1

        except Exception as e:
            logger.error(f"Market Analysis Agent error: {str(e)}")
            result = {'success': False, 'error': str(e)}
            self.performance_metrics['tasks_failed'] += 1

        finally:
            self.status = AgentStatus.IDLE
            response_time = time.time() - start_time
            self._update_avg_response_time(response_time)

        return result

    def _conduct_market_research(self, query: str, industry: str, region: str) -> Dict[str, Any]:
        """Conduct comprehensive market research"""
        # Construct search queries
        search_queries = [
            f"{industry} market size {region} 2024",
            f"{industry} market trends {region}",
            f"{industry} growth forecast {region}",
            f"{query} market analysis {region}"
        ]

        search_results = []
        for search_query in search_queries:
            result = self._web_search(search_query, num=5)
            if result.get('success'):
                search_results.extend(result.get('results', []))

        # Analyze results with LLM
        context = "\n".join([
            f"Title: {r.get('title', '')}, Snippet: {r.get('snippet', '')}" 
            for r in search_results[:20]
        ])

        prompt = f"""
        As a market analysis expert, analyze the following market research data for {industry} in {region}:

        Query: {query}

        Research Data:
        {context}

        Provide a comprehensive market analysis including:
        1. Market size and growth rate
        2. Key market trends
        3. Major market drivers
        4. Market challenges
        5. Growth opportunities
        6. Regional considerations
        7. Market forecast (next 2-3 years)

        Format the response as a structured JSON object with clear sections.
        """

        llm_result = self._invoke_llm(prompt)

        self._add_to_context({
            'type': 'market_research',
            'query': query,
            'industry': industry,
            'region': region,
            'results_count': len(search_results)
        })

        return {
            'success': llm_result.get('success', False),
            'analysis': llm_result.get('text', ''),
            'raw_data': search_results,
            'query': query,
            'industry': industry,
            'region': region,
            'data_sources': len(search_results)
        }

    def _analyze_trends(self, query: str, industry: str) -> Dict[str, Any]:
        """Analyze market trends"""
        search_queries = [
            f"{industry} trends 2024 2025",
            f"{industry} emerging trends",
            f"{industry} future outlook",
            f"{query} trend analysis"
        ]

        search_results = []
        for search_query in search_queries:
            result = self._web_search(search_query)
            if result.get('success'):
                search_results.extend(result.get('results', []))

        context = "\n".join([
            f"Title: {r.get('title', '')}, Snippet: {r.get('snippet', '')}" 
            for r in search_results[:15]
        ])

        prompt = f"""
        As a trend analysis expert, analyze the following data for {industry} trends:

        Query: {query}

        Trend Data:
        {context}

        Provide a comprehensive trend analysis including:
        1. Current dominant trends
        2. Emerging trends to watch
        3. Declining trends
        4. Technology impact on trends
        5. Consumer behavior changes
        6. Trend timeline and forecast
        7. Strategic implications

        Format as structured analysis with clear insights.
        """

        llm_result = self._invoke_llm(prompt)

        return {
            'success': llm_result.get('success', False),
            'trend_analysis': llm_result.get('text', ''),
            'data_sources': len(search_results),
            'industry': industry,
            'query': query
        }

    def _analyze_competitor_landscape(self, query: str, industry: str) -> Dict[str, Any]:
        """Analyze competitive landscape"""
        search_queries = [
            f"{industry} top companies competitors",
            f"{industry} market leaders 2024",
            f"{industry} competitive analysis",
            f"{query} competitors market share"
        ]

        search_results = []
        for search_query in search_queries:
            result = self._web_search(search_query)
            if result.get('success'):
                search_results.extend(result.get('results', []))

        context = "\n".join([
            f"Title: {r.get('title', '')}, Snippet: {r.get('snippet', '')}" 
            for r in search_results[:15]
        ])

        prompt = f"""
        Analyze the competitive landscape for {industry}:

        Query: {query}

        Competitive Data:
        {context}

        Provide analysis including:
        1. Major market players
        2. Market share distribution
        3. Competitive positioning
        4. Key differentiators
        5. Competitive threats
        6. Market gaps and opportunities
        7. Competitive dynamics

        Structure the response with clear competitor profiles and insights.
        """

        llm_result = self._invoke_llm(prompt)

        return {
            'success': llm_result.get('success', False),
            'competitive_analysis': llm_result.get('text', ''),
            'data_sources': len(search_results),
            'industry': industry,
            'query': query
        }

    def _update_avg_response_time(self, response_time: float):
        """Update average response time metric"""
        current_avg = self.performance_metrics['avg_response_time']
        total_tasks = self.performance_metrics['tasks_completed'] + self.performance_metrics['tasks_failed']

        if total_tasks == 1:
            self.performance_metrics['avg_response_time'] = response_time
        else:
            # Running average calculation
            self.performance_metrics['avg_response_time'] = (
                (current_avg * (total_tasks - 1) + response_time) / total_tasks
            )

class CompetitorAnalysisAgent(BaseAgent):
    """Competitor Analysis Agent - Competitive Intelligence & Positioning"""

    def __init__(self, bedrock_client: BedrockClient, search_manager: WebSearchManager, message_bus: MessageBus):
        capabilities = [
            AgentCapability(
                name="competitor_intelligence",
                description="Gather and analyze competitor intelligence",
                input_types=["competitor_name", "industry_sector"],
                output_types=["competitor_profile", "competitive_analysis"]
            ),
            AgentCapability(
                name="positioning_analysis",
                description="Analyze competitive positioning and market gaps",
                input_types=["market_data", "competitor_data"],
                output_types=["positioning_map", "gap_analysis"]
            )
        ]

        super().__init__(
            agent_id="competitor_analysis_agent",
            name="Competitor Analysis Agent", 
            description="Specializes in competitive intelligence, positioning analysis, and strategic insights",
            capabilities=capabilities,
            bedrock_client=bedrock_client,
            search_manager=search_manager,
            message_bus=message_bus
        )

    def process_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Process competitor analysis requests"""
        start_time = time.time()
        self.status = AgentStatus.WORKING

        try:
            request_type = request.get('type', '')

            if request_type == 'competitor_profile':
                result = self._create_competitor_profile(request)
            elif request_type == 'positioning_analysis':
                result = self._analyze_positioning(request)
            elif request_type == 'competitive_intelligence':
                result = self._gather_competitive_intelligence(request)
            elif request_type == 'swot_analysis':
                result = self._conduct_swot_analysis(request)
            else:
                result = {'success': False, 'error': 'Unknown request type'}

            self.performance_metrics['tasks_completed'] += 1

        except Exception as e:
            logger.error(f"Competitor Analysis Agent error: {str(e)}")
            result = {'success': False, 'error': str(e)}
            self.performance_metrics['tasks_failed'] += 1

        finally:
            self.status = AgentStatus.IDLE
            response_time = time.time() - start_time
            self._update_avg_response_time(response_time)

        return result

    def _create_competitor_profile(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Create detailed competitor profile"""
        competitor = request.get('competitor', '')
        industry = request.get('industry', '')

        search_queries = [
            f"{competitor} company profile revenue financials",
            f"{competitor} products services offerings",
            f"{competitor} market share {industry}",
            f"{competitor} business model strategy",
            f"{competitor} recent news funding acquisitions"
        ]

        search_results = []
        for search_query in search_queries:
            result = self._web_search(search_query, num=5)
            if result.get('success'):
                search_results.extend(result.get('results', []))

        context = "\n".join([
            f"Title: {r.get('title', '')}, Snippet: {r.get('snippet', '')}" 
            for r in search_results[:25]
        ])

        prompt = f"""
        Create a comprehensive competitor profile for {competitor} in the {industry} industry:

        Available Data:
        {context}

        Generate a detailed profile including:
        1. Company Overview (history, size, headquarters)
        2. Financial Performance (revenue, growth, funding)
        3. Product/Service Portfolio
        4. Market Position and Share
        5. Business Model and Strategy
        6. Key Strengths and Advantages
        7. Weaknesses and Vulnerabilities
        8. Recent Developments and News
        9. Leadership and Key Personnel
        10. Geographic Presence

        Provide factual, data-driven insights formatted as a structured report.
        """

        llm_result = self._invoke_llm(prompt, max_tokens=1500)

        self._add_to_context({
            'type': 'competitor_profile',
            'competitor': competitor,
            'industry': industry,
            'data_points': len(search_results)
        })

        return {
            'success': llm_result.get('success', False),
            'competitor_profile': llm_result.get('text', ''),
            'competitor': competitor,
            'industry': industry,
            'data_sources': len(search_results),
            'raw_data': search_results
        }

    def _analyze_positioning(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze competitive positioning"""
        competitors = request.get('competitors', [])
        industry = request.get('industry', '')
        focus_areas = request.get('focus_areas', ['pricing', 'features', 'market_segment'])

        positioning_data = []

        for competitor in competitors:
            search_queries = [
                f"{competitor} positioning strategy {industry}",
                f"{competitor} target market customer base",
                f"{competitor} pricing strategy",
                f"{competitor} value proposition differentiation"
            ]

            comp_results = []
            for query in search_queries:
                result = self._web_search(query, num=3)
                if result.get('success'):
                    comp_results.extend(result.get('results', []))

            positioning_data.append({
                'competitor': competitor,
                'data': comp_results
            })

        # Compile context for analysis
        context_parts = []
        for comp_data in positioning_data:
            comp_context = f"\n--- {comp_data['competitor']} ---\n"
            comp_context += "\n".join([
                f"Title: {r.get('title', '')}, Snippet: {r.get('snippet', '')}" 
                for r in comp_data['data'][:5]
            ])
            context_parts.append(comp_context)

        context = "\n".join(context_parts)

        prompt = f"""
        Analyze the competitive positioning in the {industry} industry for the following competitors:
        {', '.join(competitors)}

        Focus Areas: {', '.join(focus_areas)}

        Competitive Data:
        {context}

        Provide a comprehensive positioning analysis including:
        1. Positioning Map Overview
        2. Each Competitor's Positioning Strategy
        3. Target Market Segments
        4. Value Proposition Analysis
        5. Pricing Positioning
        6. Feature/Service Differentiation
        7. Brand Positioning
        8. Market Gaps and Opportunities
        9. Competitive Overlaps and White Spaces
        10. Strategic Recommendations

        Format as a strategic analysis with actionable insights.
        """

        llm_result = self._invoke_llm(prompt, max_tokens=2000)

        return {
            'success': llm_result.get('success', False),
            'positioning_analysis': llm_result.get('text', ''),
            'competitors_analyzed': competitors,
            'industry': industry,
            'focus_areas': focus_areas,
            'total_data_points': sum(len(pd['data']) for pd in positioning_data)
        }

    def _gather_competitive_intelligence(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Gather competitive intelligence"""
        competitors = request.get('competitors', [])
        intelligence_areas = request.get('areas', ['strategy', 'products', 'partnerships', 'hiring'])

        intelligence_data = {}

        for competitor in competitors:
            comp_intel = {}

            for area in intelligence_areas:
                if area == 'strategy':
                    queries = [f"{competitor} business strategy 2024", f"{competitor} strategic initiatives"]
                elif area == 'products':
                    queries = [f"{competitor} new products launches 2024", f"{competitor} product roadmap"]
                elif area == 'partnerships':
                    queries = [f"{competitor} partnerships alliances 2024", f"{competitor} acquisitions mergers"]
                elif area == 'hiring':
                    queries = [f"{competitor} hiring jobs recruitment", f"{competitor} leadership changes"]
                else:
                    queries = [f"{competitor} {area}"]

                area_results = []
                for query in queries:
                    result = self._web_search(query, num=3)
                    if result.get('success'):
                        area_results.extend(result.get('results', []))

                comp_intel[area] = area_results

            intelligence_data[competitor] = comp_intel

        # Analyze intelligence with LLM
        context_parts = []
        for comp, intel in intelligence_data.items():
            comp_context = f"\n=== {comp} Intelligence ===\n"
            for area, data in intel.items():
                comp_context += f"\n--- {area.upper()} ---\n"
                comp_context += "\n".join([
                    f"• {r.get('title', '')}: {r.get('snippet', '')[:100]}..." 
                    for r in data[:3]
                ])
            context_parts.append(comp_context)

        context = "\n".join(context_parts)

        prompt = f"""
        Analyze the following competitive intelligence data:

        Competitors: {', '.join(competitors)}
        Intelligence Areas: {', '.join(intelligence_areas)}

        Intelligence Data:
        {context}

        Provide a comprehensive intelligence report including:
        1. Executive Summary of Key Findings
        2. Strategic Intelligence by Competitor
        3. Competitive Threats and Opportunities
        4. Market Movement Indicators
        5. Innovation and Product Intelligence
        6. Partnership and M&A Activity
        7. Talent and Leadership Changes
        8. Competitive Response Recommendations
        9. Monitoring and Alert Recommendations

        Focus on actionable insights and strategic implications.
        """

        llm_result = self._invoke_llm(prompt, max_tokens=2000)

        return {
            'success': llm_result.get('success', False),
            'intelligence_report': llm_result.get('text', ''),
            'competitors': competitors,
            'intelligence_areas': intelligence_areas,
            'data_collected': sum(
                len(area_data) for comp_data in intelligence_data.values() 
                for area_data in comp_data.values()
            )
        }

    def _conduct_swot_analysis(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Conduct SWOT analysis for competitors"""
        competitor = request.get('competitor', '')
        industry = request.get('industry', '')

        # Gather data for SWOT components
        swot_queries = {
            'strengths': [
                f"{competitor} competitive advantages strengths",
                f"{competitor} market leadership position",
                f"{competitor} core competencies"
            ],
            'weaknesses': [
                f"{competitor} weaknesses challenges problems",
                f"{competitor} customer complaints issues",
                f"{competitor} competitive disadvantages"
            ],
            'opportunities': [
                f"{competitor} growth opportunities expansion",
                f"{competitor} market opportunities trends",
                f"{industry} emerging opportunities"
            ],
            'threats': [
                f"{competitor} competitive threats risks",
                f"{competitor} market threats challenges",
                f"{industry} industry threats disruption"
            ]
        }

        swot_data = {}
        for component, queries in swot_queries.items():
            component_results = []
            for query in queries:
                result = self._web_search(query, num=3)
                if result.get('success'):
                    component_results.extend(result.get('results', []))
            swot_data[component] = component_results

        # Build context for analysis
        context_parts = []
        for component, data in swot_data.items():
            component_context = f"\n--- {component.upper()} ---\n"
            component_context += "\n".join([
                f"• {r.get('title', '')}: {r.get('snippet', '')[:150]}..." 
                for r in data[:4]
            ])
            context_parts.append(component_context)

        context = "\n".join(context_parts)

        prompt = f"""
        Conduct a comprehensive SWOT analysis for {competitor} in the {industry} industry:

        Research Data:
        {context}

        Provide a detailed SWOT analysis with:

        STRENGTHS:
        - Internal competitive advantages
        - Core competencies and capabilities
        - Resource advantages
        - Market position strengths

        WEAKNESSES:
        - Internal limitations and challenges
        - Resource constraints
        - Competitive disadvantages
        - Operational weaknesses

        OPPORTUNITIES:
        - External growth opportunities
        - Market expansion possibilities
        - Technology and trend opportunities
        - Partnership and acquisition opportunities

        THREATS:
        - External competitive threats
        - Market and industry threats
        - Regulatory and economic threats
        - Technology disruption risks

        For each quadrant, provide 4-6 specific, actionable points with brief explanations.
        Conclude with strategic implications and recommendations.
        """

        llm_result = self._invoke_llm(prompt, max_tokens=1800)

        return {
            'success': llm_result.get('success', False),
            'swot_analysis': llm_result.get('text', ''),
            'competitor': competitor,
            'industry': industry,
            'data_sources': sum(len(data) for data in swot_data.values())
        }

    def _update_avg_response_time(self, response_time: float):
        """Update average response time metric"""
        current_avg = self.performance_metrics['avg_response_time']
        total_tasks = self.performance_metrics['tasks_completed'] + self.performance_metrics['tasks_failed']

        if total_tasks == 1:
            self.performance_metrics['avg_response_time'] = response_time
        else:
            self.performance_metrics['avg_response_time'] = (
                (current_avg * (total_tasks - 1) + response_time) / total_tasks
            )

class PricingStrategyAgent(BaseAgent):
    """Pricing Strategy Agent - Dynamic Pricing & Revenue Optimization"""

    def __init__(self, bedrock_client: BedrockClient, search_manager: WebSearchManager, message_bus: MessageBus):
        capabilities = [
            AgentCapability(
                name="pricing_analysis",
                description="Analyze pricing strategies and market pricing",
                input_types=["product_data", "market_data", "competitor_data"],
                output_types=["pricing_analysis", "price_recommendations"]
            ),
            AgentCapability(
                name="revenue_optimization",
                description="Optimize pricing for revenue maximization",
                input_types=["sales_data", "customer_data", "market_conditions"],
                output_types=["optimization_strategy", "revenue_forecast"]
            )
        ]

        super().__init__(
            agent_id="pricing_strategy_agent",
            name="Pricing Strategy Agent",
            description="Specializes in pricing analysis, strategy development, and revenue optimization",
            capabilities=capabilities,
            bedrock_client=bedrock_client,
            search_manager=search_manager,
            message_bus=message_bus
        )

    def process_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Process pricing strategy requests"""
        start_time = time.time()
        self.status = AgentStatus.WORKING

        try:
            request_type = request.get('type', '')

            if request_type == 'competitive_pricing':
                result = self._analyze_competitive_pricing(request)
            elif request_type == 'pricing_optimization':
                result = self._optimize_pricing_strategy(request)
            elif request_type == 'price_elasticity':
                result = self._analyze_price_elasticity(request)
            elif request_type == 'revenue_modeling':
                result = self._create_revenue_model(request)
            else:
                result = {'success': False, 'error': 'Unknown request type'}

            self.performance_metrics['tasks_completed'] += 1

        except Exception as e:
            logger.error(f"Pricing Strategy Agent error: {str(e)}")
            result = {'success': False, 'error': str(e)}
            self.performance_metrics['tasks_failed'] += 1

        finally:
            self.status = AgentStatus.IDLE
            response_time = time.time() - start_time
            self._update_avg_response_time(response_time)

        return result

    def _analyze_competitive_pricing(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze competitive pricing landscape"""
        product_category = request.get('product_category', '')
        competitors = request.get('competitors', [])
        market_segment = request.get('market_segment', 'general')

        # Gather pricing data for each competitor
        pricing_data = {}

        for competitor in competitors:
            pricing_queries = [
                f"{competitor} {product_category} pricing prices cost",
                f"{competitor} price list {product_category}",
                f"{competitor} pricing strategy {product_category}",
                f"{competitor} {product_category} plans packages pricing"
            ]

            competitor_results = []
            for query in pricing_queries:
                result = self._web_search(query, num=4)
                if result.get('success'):
                    competitor_results.extend(result.get('results', []))

            pricing_data[competitor] = competitor_results

        # Also search for general pricing trends
        market_queries = [
            f"{product_category} average price market {market_segment}",
            f"{product_category} pricing trends 2024",
            f"{product_category} price comparison analysis"
        ]

        market_results = []
        for query in market_queries:
            result = self._web_search(query, num=5)
            if result.get('success'):
                market_results.extend(result.get('results', []))

        # Build context for analysis
        context_parts = [f"=== MARKET PRICING TRENDS ({product_category}) ==="]
        context_parts.append("\n".join([
            f"• {r.get('title', '')}: {r.get('snippet', '')}" 
            for r in market_results[:8]
        ]))

        for competitor, data in pricing_data.items():
            context_parts.append(f"\n=== {competitor} PRICING ===")
            context_parts.append("\n".join([
                f"• {r.get('title', '')}: {r.get('snippet', '')}" 
                for r in data[:6]
            ]))

        context = "\n".join(context_parts)

        prompt = f"""
        Analyze the competitive pricing landscape for {product_category} in the {market_segment} market:

        Competitors: {', '.join(competitors)}

        Pricing Intelligence Data:
        {context}

        Provide a comprehensive competitive pricing analysis including:

        1. MARKET PRICING OVERVIEW
        - Average price ranges
        - Pricing models and structures
        - Market pricing trends

        2. COMPETITOR PRICING ANALYSIS
        For each competitor, analyze:
        - Pricing strategy and positioning
        - Price points and tiers
        - Value proposition vs. price
        - Pricing advantages/disadvantages

        3. COMPETITIVE PRICING MAP
        - Price positioning matrix
        - Value-price quadrants
        - Pricing gaps and opportunities

        4. PRICING INSIGHTS
        - Key pricing patterns
        - Competitive pricing threats
        - Pricing differentiation opportunities

        5. STRATEGIC RECOMMENDATIONS
        - Optimal pricing positioning
        - Competitive pricing responses
        - Revenue optimization opportunities

        Provide specific, actionable insights with data-driven recommendations.
        """

        llm_result = self._invoke_llm(prompt, max_tokens=2000)

        self._add_to_context({
            'type': 'competitive_pricing',
            'product_category': product_category,
            'competitors': competitors,
            'market_segment': market_segment
        })

        return {
            'success': llm_result.get('success', False),
            'pricing_analysis': llm_result.get('text', ''),
            'product_category': product_category,
            'competitors_analyzed': competitors,
            'market_segment': market_segment,
            'data_sources': len(market_results) + sum(len(data) for data in pricing_data.values())
        }

    def _optimize_pricing_strategy(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Develop optimized pricing strategy"""
        product = request.get('product', '')
        business_model = request.get('business_model', 'B2B')
        objectives = request.get('objectives', ['revenue_maximization'])
        constraints = request.get('constraints', [])

        # Research pricing strategies and best practices
        strategy_queries = [
            f"{product} pricing strategy best practices {business_model}",
            f"{business_model} pricing optimization strategies",
            f"dynamic pricing {product} industry",
            f"revenue optimization pricing models {business_model}",
            f"pricing psychology {product} customer behavior"
        ]

        strategy_results = []
        for query in strategy_queries:
            result = self._web_search(query, num=4)
            if result.get('success'):
                strategy_results.extend(result.get('results', []))

        # Research industry-specific pricing approaches
        industry_queries = [
            f"{product} industry pricing benchmarks",
            f"pricing trends {product} market 2024",
            f"{product} subscription pricing freemium models"
        ]

        industry_results = []
        for query in industry_queries:
            result = self._web_search(query, num=3)
            if result.get('success'):
                industry_results.extend(result.get('results', []))

        context = f"""
        === PRICING STRATEGY RESEARCH ===
        {chr(10).join([f"• {r.get('title', '')}: {r.get('snippet', '')}" for r in strategy_results[:10]])}

        === INDUSTRY PRICING INSIGHTS ===
        {chr(10).join([f"• {r.get('title', '')}: {r.get('snippet', '')}" for r in industry_results[:8]])}
        """

        prompt = f"""
        Develop an optimized pricing strategy for {product} with the following parameters:

        Business Model: {business_model}
        Objectives: {', '.join(objectives)}
        Constraints: {', '.join(constraints) if constraints else 'None specified'}

        Market Research:
        {context}

        Create a comprehensive pricing optimization strategy including:

        1. PRICING STRATEGY FRAMEWORK
        - Recommended pricing model
        - Pricing structure and tiers
        - Value-based pricing approach

        2. PRICING OPTIMIZATION TACTICS
        - Dynamic pricing opportunities
        - Price testing strategies
        - Segmented pricing approaches

        3. REVENUE OPTIMIZATION
        - Revenue maximization tactics
        - Customer lifetime value optimization
        - Upselling and cross-selling pricing

        4. IMPLEMENTATION ROADMAP
        - Pricing rollout strategy
        - Testing and validation plan
        - Performance monitoring metrics

        5. RISK MITIGATION
        - Competitive response scenarios
        - Customer churn prevention
        - Price sensitivity management

        6. FINANCIAL PROJECTIONS
        - Revenue impact estimates
        - Margin optimization potential
        - ROI projections

        Provide specific, implementable recommendations with clear rationale.
        """

        llm_result = self._invoke_llm(prompt, max_tokens=2200)

        return {
            'success': llm_result.get('success', False),
            'pricing_strategy': llm_result.get('text', ''),
            'product': product,
            'business_model': business_model,
            'objectives': objectives,
            'research_sources': len(strategy_results) + len(industry_results)
        }

    def _analyze_price_elasticity(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze price elasticity and sensitivity"""
        product_category = request.get('product_category', '')
        market_segment = request.get('market_segment', '')
        customer_type = request.get('customer_type', 'B2B')

        # Research price elasticity data and studies
        elasticity_queries = [
            f"{product_category} price elasticity demand analysis",
            f"price sensitivity {product_category} {customer_type}",
            f"{product_category} pricing psychology customer behavior",
            f"demand elasticity {product_category} market research",
            f"price optimization {product_category} case studies"
        ]

        elasticity_results = []
        for query in elasticity_queries:
            result = self._web_search(query, num=4)
            if result.get('success'):
                elasticity_results.extend(result.get('results', []))

        # Research market-specific factors
        market_queries = [
            f"{market_segment} price sensitivity factors",
            f"{customer_type} pricing decision factors",
            f"{product_category} substitution effects pricing"
        ]

        market_results = []
        for query in market_queries:
            result = self._web_search(query, num=3)
            if result.get('success'):
                market_results.extend(result.get('results', []))

        context = f"""
        === PRICE ELASTICITY RESEARCH ===
        {chr(10).join([f"• {r.get('title', '')}: {r.get('snippet', '')}" for r in elasticity_results[:12]])}

        === MARKET SENSITIVITY FACTORS ===
        {chr(10).join([f"• {r.get('title', '')}: {r.get('snippet', '')}" for r in market_results[:6]])}
        """

        prompt = f"""
        Analyze price elasticity and sensitivity for {product_category} in the {market_segment} segment:

        Customer Type: {customer_type}

        Research Data:
        {context}

        Provide a comprehensive price elasticity analysis including:

        1. PRICE ELASTICITY ASSESSMENT
        - Estimated price elasticity coefficient
        - Demand sensitivity analysis
        - Elasticity by customer segment

        2. PRICE SENSITIVITY FACTORS
        - Key factors influencing price sensitivity
        - Customer decision-making drivers
        - Value perception factors

        3. MARKET DYNAMICS
        - Substitution effects and alternatives
        - Competitive response elasticity
        - Market maturity impact

        4. CUSTOMER SEGMENTATION
        - Price-sensitive vs. value-focused segments
        - Elasticity by customer characteristics
        - Willingness-to-pay analysis

        5. PRICING IMPLICATIONS
        - Optimal price point recommendations
        - Price increase/decrease scenarios
        - Revenue impact projections

        6. TESTING RECOMMENDATIONS
        - A/B testing framework
        - Price experiment design
        - Metrics to monitor

        Provide quantitative insights where possible and actionable recommendations.
        """

        llm_result = self._invoke_llm(prompt, max_tokens=1800)

        return {
            'success': llm_result.get('success', False),
            'elasticity_analysis': llm_result.get('text', ''),
            'product_category': product_category,
            'market_segment': market_segment,
            'customer_type': customer_type,
            'research_sources': len(elasticity_results) + len(market_results)
        }

    def _create_revenue_model(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Create revenue forecasting model"""
        business_type = request.get('business_type', '')
        revenue_streams = request.get('revenue_streams', [])
        market_size = request.get('market_size', 'unknown')
        time_horizon = request.get('time_horizon', '12 months')

        # Research revenue modeling approaches
        modeling_queries = [
            f"{business_type} revenue forecasting models",
            f"revenue projection methodology {business_type}",
            f"{business_type} financial modeling best practices",
            f"revenue growth forecasting techniques"
        ]

        modeling_results = []
        for query in modeling_queries:
            result = self._web_search(query, num=4)
            if result.get('success'):
                modeling_results.extend(result.get('results', []))

        # Research industry benchmarks
        benchmark_queries = [
            f"{business_type} revenue growth benchmarks",
            f"{business_type} industry metrics KPIs",
            f"revenue per customer {business_type} averages"
        ]

        benchmark_results = []
        for query in benchmark_queries:
            result = self._web_search(query, num=3)
            if result.get('success'):
                benchmark_results.extend(result.get('results', []))

        context = f"""
        === REVENUE MODELING RESEARCH ===
        {chr(10).join([f"• {r.get('title', '')}: {r.get('snippet', '')}" for r in modeling_results[:10]])}

        === INDUSTRY BENCHMARKS ===
        {chr(10).join([f"• {r.get('title', '')}: {r.get('snippet', '')}" for r in benchmark_results[:8]])}
        """

        prompt = f"""
        Create a comprehensive revenue model for a {business_type} business:

        Revenue Streams: {', '.join(revenue_streams) if revenue_streams else 'To be determined'}
        Market Size: {market_size}
        Time Horizon: {time_horizon}

        Research Foundation:
        {context}

        Develop a detailed revenue model including:

        1. REVENUE MODEL FRAMEWORK
        - Revenue stream identification and categorization
        - Pricing model for each stream
        - Customer acquisition and retention assumptions

        2. FINANCIAL PROJECTIONS
        - Monthly/quarterly revenue forecasts
        - Growth rate assumptions and justification
        - Scenario analysis (conservative, base, optimistic)

        3. KEY METRICS AND DRIVERS
        - Customer acquisition cost (CAC)
        - Customer lifetime value (CLV)
        - Monthly/annual recurring revenue (MRR/ARR)
        - Churn rates and retention metrics

        4. MARKET PENETRATION MODEL
        - Total addressable market (TAM) analysis
        - Market share assumptions
        - Competitive positioning impact

        5. SENSITIVITY ANALYSIS
        - Impact of pricing changes
        - Customer acquisition rate variations
        - Market condition scenarios

        6. VALIDATION AND BENCHMARKING
        - Industry benchmark comparisons
        - Model validation approaches
        - Key assumptions to test

        7. IMPLEMENTATION TRACKING
        - KPIs to monitor
        - Model refinement process
        - Reporting framework

        Provide specific formulas, calculations, and actionable insights.
        """

        llm_result = self._invoke_llm(prompt, max_tokens=2200)

        return {
            'success': llm_result.get('success', False),
            'revenue_model': llm_result.get('text', ''),
            'business_type': business_type,
            'revenue_streams': revenue_streams,
            'time_horizon': time_horizon,
            'research_sources': len(modeling_results) + len(benchmark_results)
        }

    def _update_avg_response_time(self, response_time: float):
        """Update average response time metric"""
        current_avg = self.performance_metrics['avg_response_time']
        total_tasks = self.performance_metrics['tasks_completed'] + self.performance_metrics['tasks_failed']

        if total_tasks == 1:
            self.performance_metrics['avg_response_time'] = response_time
        else:
            self.performance_metrics['avg_response_time'] = (
                (current_avg * (total_tasks - 1) + response_time) / total_tasks
            )

# Continue with Risk Assessment and Customer Behavior agents...
# (Due to length constraints, I'll create the rest in separate code blocks)

class RiskAssessmentAgent(BaseAgent):
    """Risk Assessment Agent - Risk Analysis & Scenario Planning"""

    def __init__(self, bedrock_client: BedrockClient, search_manager: WebSearchManager, message_bus: MessageBus):
        capabilities = [
            AgentCapability(
                name="risk_analysis",
                description="Conduct comprehensive risk assessment and analysis",
                input_types=["business_data", "market_data", "financial_data"],
                output_types=["risk_report", "mitigation_strategies"]
            ),
            AgentCapability(
                name="scenario_planning",
                description="Develop and analyze business scenarios",
                input_types=["market_conditions", "assumptions", "variables"],
                output_types=["scenario_models", "contingency_plans"]
            )
        ]

        super().__init__(
            agent_id="risk_assessment_agent",
            name="Risk Assessment Agent",
            description="Specializes in risk analysis, assessment, and scenario planning",
            capabilities=capabilities,
            bedrock_client=bedrock_client,
            search_manager=search_manager,
            message_bus=message_bus
        )

    def process_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Process risk assessment requests"""
        start_time = time.time()
        self.status = AgentStatus.WORKING

        try:
            request_type = request.get('type', '')

            if request_type == 'business_risk_assessment':
                result = self._conduct_business_risk_assessment(request)
            elif request_type == 'market_risk_analysis':
                result = self._analyze_market_risks(request)
            elif request_type == 'scenario_planning':
                result = self._develop_scenario_plans(request)
            elif request_type == 'risk_mitigation':
                result = self._develop_mitigation_strategies(request)
            else:
                result = {'success': False, 'error': 'Unknown request type'}

            self.performance_metrics['tasks_completed'] += 1

        except Exception as e:
            logger.error(f"Risk Assessment Agent error: {str(e)}")
            result = {'success': False, 'error': str(e)}
            self.performance_metrics['tasks_failed'] += 1

        finally:
            self.status = AgentStatus.IDLE
            response_time = time.time() - start_time
            self._update_avg_response_time(response_time)

        return result

    def _conduct_business_risk_assessment(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Conduct comprehensive business risk assessment"""
        business_type = request.get('business_type', '')
        industry = request.get('industry', '')
        company_size = request.get('company_size', 'medium')
        geographic_scope = request.get('geographic_scope', 'domestic')

        # Research business risks by category
        risk_categories = {
            'operational': [
                f"{business_type} operational risks challenges",
                f"{industry} supply chain risks",
                f"business continuity risks {industry}"
            ],
            'financial': [
                f"{business_type} financial risks cash flow",
                f"{industry} financial challenges economic risks",
                f"credit risks {business_type} industry"
            ],
            'strategic': [
                f"{business_type} strategic risks market changes",
                f"{industry} disruption risks competition",
                f"technology disruption {industry} risks"
            ],
            'compliance': [
                f"{industry} regulatory risks compliance",
                f"{business_type} legal risks regulations",
                f"compliance challenges {industry} 2024"
            ],
            'reputation': [
                f"{business_type} reputation risks brand",
                f"{industry} reputational challenges",
                f"social media risks {business_type}"
            ]
        }

        risk_data = {}
        for category, queries in risk_categories.items():
            category_results = []
            for query in queries:
                result = self._web_search(query, num=3)
                if result.get('success'):
                    category_results.extend(result.get('results', []))
            risk_data[category] = category_results

        # Additional context-specific research
        context_queries = [
            f"{company_size} company risks {industry}",
            f"{geographic_scope} business risks {industry}",
            f"emerging risks {industry} 2024 2025"
        ]

        context_results = []
        for query in context_queries:
            result = self._web_search(query, num=4)
            if result.get('success'):
                context_results.extend(result.get('results', []))

        # Build comprehensive context
        context_parts = []
        for category, data in risk_data.items():
            context_parts.append(f"\n=== {category.upper()} RISKS ===")
            context_parts.append("\n".join([
                f"• {r.get('title', '')}: {r.get('snippet', '')[:200]}..." 
                for r in data[:4]
            ]))

        context_parts.append("\n=== CONTEXT-SPECIFIC RISKS ===")
        context_parts.append("\n".join([
            f"• {r.get('title', '')}: {r.get('snippet', '')[:200]}..." 
            for r in context_results[:6]
        ]))

        context = "\n".join(context_parts)

        prompt = f"""
        Conduct a comprehensive business risk assessment for a {company_size} {business_type} company in the {industry} industry with {geographic_scope} operations:

        Risk Intelligence Data:
        {context}

        Provide a detailed risk assessment including:

        1. EXECUTIVE RISK SUMMARY
        - Top 5 critical risks
        - Overall risk profile assessment
        - Risk priority matrix

        2. OPERATIONAL RISKS
        - Supply chain and logistics risks
        - Technology and system risks
        - Human resources and talent risks
        - Process and quality risks

        3. FINANCIAL RISKS
        - Cash flow and liquidity risks
        - Credit and payment risks
        - Currency and market risks
        - Investment and capital risks

        4. STRATEGIC RISKS
        - Competitive and market risks
        - Innovation and disruption risks
        - Merger and acquisition risks
        - Strategic execution risks

        5. COMPLIANCE AND LEGAL RISKS
        - Regulatory compliance risks
        - Legal and litigation risks
        - Data privacy and security risks
        - Environmental and social risks

        6. REPUTATIONAL RISKS
        - Brand and image risks
        - Customer satisfaction risks
        - Social media and PR risks
        - Stakeholder relationship risks

        7. RISK QUANTIFICATION
        - Probability and impact assessment
        - Financial impact estimates
        - Risk exposure calculations
        - Risk tolerance evaluation

        8. MONITORING AND EARLY WARNING INDICATORS
        - Key risk indicators (KRIs)
        - Monitoring frameworks
        - Alert systems and triggers

        For each risk category, provide:
        - Risk description and root causes
        - Probability (Low/Medium/High)
        - Impact severity (Low/Medium/High/Critical)
        - Current mitigation measures
        - Residual risk level
        - Priority for action

        Focus on actionable, business-specific insights.
        """

        llm_result = self._invoke_llm(prompt, max_tokens=2500)

        self._add_to_context({
            'type': 'business_risk_assessment',
            'business_type': business_type,
            'industry': industry,
            'company_size': company_size,
            'geographic_scope': geographic_scope
        })

        return {
            'success': llm_result.get('success', False),
            'risk_assessment': llm_result.get('text', ''),
            'business_type': business_type,
            'industry': industry,
            'company_size': company_size,
            'geographic_scope': geographic_scope,
            'risk_categories_analyzed': len(risk_categories),
            'total_data_sources': sum(len(data) for data in risk_data.values()) + len(context_results)
        }

    def _update_avg_response_time(self, response_time: float):
        """Update average response time metric"""
        current_avg = self.performance_metrics['avg_response_time']
        total_tasks = self.performance_metrics['tasks_completed'] + self.performance_metrics['tasks_failed']

        if total_tasks == 1:
            self.performance_metrics['avg_response_time'] = response_time
        else:
            self.performance_metrics['avg_response_time'] = (
                (current_avg * (total_tasks - 1) + response_time) / total_tasks
            )

class CustomerBehaviorAgent(BaseAgent):
    """Customer Behavior Agent - Consumer Psychology & Purchasing Patterns"""

    def __init__(self, bedrock_client: BedrockClient, search_manager: WebSearchManager, message_bus: MessageBus):
        capabilities = [
            AgentCapability(
                name="behavior_analysis",
                description="Analyze customer behavior patterns and psychology",
                input_types=["customer_data", "market_research", "behavioral_data"],
                output_types=["behavior_analysis", "customer_insights"]
            ),
            AgentCapability(
                name="purchasing_patterns",
                description="Identify and analyze purchasing patterns and trends",
                input_types=["sales_data", "customer_journey", "market_segments"],
                output_types=["pattern_analysis", "purchase_predictions"]
            )
        ]

        super().__init__(
            agent_id="customer_behavior_agent",
            name="Customer Behavior Agent",
            description="Specializes in customer behavior analysis and purchasing pattern recognition",
            capabilities=capabilities,
            bedrock_client=bedrock_client,
            search_manager=search_manager,
            message_bus=message_bus
        )

    def process_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Process customer behavior analysis requests"""
        start_time = time.time()
        self.status = AgentStatus.WORKING

        try:
            request_type = request.get('type', '')

            if request_type == 'behavior_analysis':
                result = self._analyze_customer_behavior(request)
            elif request_type == 'purchase_patterns':
                result = self._analyze_purchase_patterns(request)
            elif request_type == 'customer_segmentation':
                result = self._analyze_customer_segments(request)
            elif request_type == 'journey_analysis':
                result = self._analyze_customer_journey(request)
            else:
                result = {'success': False, 'error': 'Unknown request type'}

            self.performance_metrics['tasks_completed'] += 1

        except Exception as e:
            logger.error(f"Customer Behavior Agent error: {str(e)}")
            result = {'success': False, 'error': str(e)}
            self.performance_metrics['tasks_failed'] += 1

        finally:
            self.status = AgentStatus.IDLE
            response_time = time.time() - start_time
            self._update_avg_response_time(response_time)

        return result

    def _analyze_customer_behavior(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze customer behavior patterns"""
        industry = request.get('industry', '')
        customer_type = request.get('customer_type', 'B2C')
        product_category = request.get('product_category', '')
        demographic = request.get('demographic', 'general')

        # Research customer behavior patterns
        behavior_queries = [
            f"{customer_type} customer behavior {industry} psychology",
            f"{product_category} buying behavior consumer psychology",
            f"customer decision making {industry} patterns",
            f"{demographic} consumer behavior trends 2024",
            f"purchase psychology {product_category} motivations"
        ]

        behavior_results = []
        for query in behavior_queries:
            result = self._web_search(query, num=4)
            if result.get('success'):
                behavior_results.extend(result.get('results', []))

        # Research specific behavioral factors
        factor_queries = [
            f"customer loyalty {industry} retention factors",
            f"price sensitivity {customer_type} {product_category}",
            f"social influence customer behavior {industry}",
            f"digital behavior {customer_type} online shopping"
        ]

        factor_results = []
        for query in factor_queries:
            result = self._web_search(query, num=3)
            if result.get('success'):
                factor_results.extend(result.get('results', []))

        context = f"""
        === CUSTOMER BEHAVIOR RESEARCH ===
        {chr(10).join([f"• {r.get('title', '')}: {r.get('snippet', '')}" for r in behavior_results[:15]])}

        === BEHAVIORAL FACTORS ===
        {chr(10).join([f"• {r.get('title', '')}: {r.get('snippet', '')}" for r in factor_results[:10]])}
        """

        prompt = f"""
        Analyze customer behavior for {customer_type} customers in the {industry} industry, specifically for {product_category} products targeting {demographic} demographic:

        Behavioral Research Data:
        {context}

        Provide a comprehensive customer behavior analysis including:

        1. BEHAVIORAL PROFILE OVERVIEW
        - Key behavioral characteristics
        - Primary motivations and drivers
        - Decision-making patterns
        - Preferred interaction channels

        2. PURCHASE DECISION FACTORS
        - Primary decision criteria
        - Influence hierarchy (price, quality, brand, etc.)
        - Information sources and research behavior
        - Decision timeline and process

        3. PSYCHOLOGICAL DRIVERS
        - Emotional triggers and motivations
        - Rational vs. emotional decision factors
        - Social and cultural influences
        - Risk perception and trust factors

        4. DIGITAL BEHAVIOR PATTERNS
        - Online research and shopping behavior
        - Social media influence and engagement
        - Mobile vs. desktop preferences
        - Digital touchpoint interactions

        5. LOYALTY AND RETENTION FACTORS
        - Customer loyalty drivers
        - Switching behavior and triggers
        - Satisfaction and retention factors
        - Advocacy and word-of-mouth patterns

        6. SEGMENT VARIATIONS
        - Behavioral differences by segment
        - Demographic influence on behavior
        - Geographic and cultural variations
        - Generational behavior patterns

        7. BEHAVIORAL TRENDS
        - Emerging behavior patterns
        - Post-pandemic behavior changes
        - Technology adoption impact
        - Future behavior predictions

        8. ACTIONABLE INSIGHTS
        - Marketing strategy implications
        - Customer experience optimization
        - Product development insights
        - Communication strategy recommendations

        Focus on data-driven insights with practical applications.
        """

        llm_result = self._invoke_llm(prompt, max_tokens=2200)

        self._add_to_context({
            'type': 'behavior_analysis',
            'industry': industry,
            'customer_type': customer_type,
            'product_category': product_category,
            'demographic': demographic
        })

        return {
            'success': llm_result.get('success', False),
            'behavior_analysis': llm_result.get('text', ''),
            'industry': industry,
            'customer_type': customer_type,
            'product_category': product_category,
            'demographic': demographic,
            'research_sources': len(behavior_results) + len(factor_results)
        }

    def _update_avg_response_time(self, response_time: float):
        """Update average response time metric"""
        current_avg = self.performance_metrics['avg_response_time']
        total_tasks = self.performance_metrics['tasks_completed'] + self.performance_metrics['tasks_failed']

        if total_tasks == 1:
            self.performance_metrics['avg_response_time'] = response_time
        else:
            self.performance_metrics['avg_response_time'] = (
                (current_avg * (total_tasks - 1) + response_time) / total_tasks
            )

# Now let's continue with the supervisor and orchestration classes...

class SupervisorAgent:
    """Supervisor Agent for coordinating multi-agent workflows"""

    def __init__(self, 
                 bedrock_client: BedrockClient, 
                 search_manager: WebSearchManager,
                 message_bus: MessageBus):

        self.bedrock_client = bedrock_client
        self.search_manager = search_manager
        self.message_bus = message_bus
        self.agent_id = "supervisor_agent"
        self.name = "Supervisor Agent"

        # Initialize sub-agents
        self.agents = {
            'market_analysis': MarketAnalysisAgent(bedrock_client, search_manager, message_bus),
            'competitor_analysis': CompetitorAnalysisAgent(bedrock_client, search_manager, message_bus),
            'pricing_strategy': PricingStrategyAgent(bedrock_client, search_manager, message_bus),
            'risk_assessment': RiskAssessmentAgent(bedrock_client, search_manager, message_bus),
            'customer_behavior': CustomerBehaviorAgent(bedrock_client, search_manager, message_bus)
        }

        # Task tracking
        self.active_workflows = {}
        self.completed_workflows = {}

        # Subscribe to message bus
        self.message_bus.subscribe(self.agent_id, self._receive_message)

        logger.info("Supervisor Agent initialized with 5 sub-agents")

    def _receive_message(self, message: Message):
        """Receive messages from sub-agents"""
        if message.message_type == MessageType.RESULT:
            self._handle_agent_result(message)
        elif message.message_type == MessageType.REQUEST:
            self._handle_agent_request(message)

    def _handle_agent_result(self, message: Message):
        """Handle results from sub-agents"""
        workflow_id = message.content.get('workflow_id')
        if workflow_id in self.active_workflows:
            workflow = self.active_workflows[workflow_id]
            workflow['results'][message.sender] = message.content

            # Check if all required agents have completed
            if self._is_workflow_complete(workflow):
                self._complete_workflow(workflow_id)

    def _handle_agent_request(self, message: Message):
        """Handle requests from sub-agents for information or coordination"""
        # Implement inter-agent communication logic
        pass

    def execute_business_analysis(self, analysis_request: Dict[str, Any]) -> Dict[str, Any]:
        """Execute comprehensive business analysis using all agents"""
        workflow_id = str(uuid.uuid4())

        # Decompose the analysis request
        tasks = self._decompose_analysis_request(analysis_request)

        # Create workflow tracking
        workflow = {
            'id': workflow_id,
            'request': analysis_request,
            'tasks': tasks,
            'results': {},
            'status': 'active',
            'start_time': datetime.now(),
            'agents_involved': list(tasks.keys())
        }

        self.active_workflows[workflow_id] = workflow

        # Execute tasks in parallel
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = {}

            for agent_key, task in tasks.items():
                if agent_key in self.agents:
                    agent = self.agents[agent_key]
                    future = executor.submit(agent.process_request, task)
                    futures[agent_key] = future

            # Collect results
            results = {}
            for agent_key, future in futures.items():
                try:
                    result = future.result(timeout=300)  # 5 minute timeout
                    results[agent_key] = result
                except Exception as e:
                    logger.error(f"Agent {agent_key} failed: {str(e)}")
                    results[agent_key] = {'success': False, 'error': str(e)}

        # Synthesize results
        synthesis = self._synthesize_results(analysis_request, results)

        # Complete workflow
        workflow['results'] = results
        workflow['synthesis'] = synthesis
        workflow['status'] = 'completed'
        workflow['end_time'] = datetime.now()

        self.completed_workflows[workflow_id] = workflow
        if workflow_id in self.active_workflows:
            del self.active_workflows[workflow_id]

        return {
            'workflow_id': workflow_id,
            'success': True,
            'synthesis': synthesis,
            'agent_results': results,
            'execution_time': (workflow['end_time'] - workflow['start_time']).total_seconds()
        }

    def _decompose_analysis_request(self, request: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """Decompose analysis request into tasks for each agent"""
        business_type = request.get('business_type', '')
        industry = request.get('industry', '')
        analysis_scope = request.get('scope', 'comprehensive')
        specific_questions = request.get('questions', [])

        tasks = {}

        # Market Analysis Agent tasks
        tasks['market_analysis'] = {
            'type': 'market_research',
            'query': f"{business_type} {industry} market analysis",
            'industry': industry,
            'region': request.get('region', 'global')
        }

        # Competitor Analysis Agent tasks
        tasks['competitor_analysis'] = {
            'type': 'competitive_intelligence',
            'competitors': request.get('competitors', []),
            'industry': industry,
            'areas': ['strategy', 'products', 'partnerships']
        }

        # Pricing Strategy Agent tasks
        tasks['pricing_strategy'] = {
            'type': 'competitive_pricing',
            'product_category': request.get('product_category', business_type),
            'competitors': request.get('competitors', []),
            'market_segment': request.get('market_segment', 'general')
        }

        # Risk Assessment Agent tasks
        tasks['risk_assessment'] = {
            'type': 'business_risk_assessment',
            'business_type': business_type,
            'industry': industry,
            'company_size': request.get('company_size', 'medium'),
            'geographic_scope': request.get('geographic_scope', 'domestic')
        }

        # Customer Behavior Agent tasks
        tasks['customer_behavior'] = {
            'type': 'behavior_analysis',
            'industry': industry,
            'customer_type': request.get('customer_type', 'B2C'),
            'product_category': request.get('product_category', business_type),
            'demographic': request.get('target_demographic', 'general')
        }

        return tasks

    def _synthesize_results(self, original_request: Dict[str, Any], results: Dict[str, Any]) -> Dict[str, Any]:
        """Synthesize results from all agents into comprehensive analysis"""

        # Compile all analysis text
        analysis_parts = []
        for agent_key, result in results.items():
            if result.get('success'):
                if 'analysis' in result:
                    analysis_parts.append(f"=== {agent_key.upper().replace('_', ' ')} ===\n{result['analysis']}")
                elif 'competitive_analysis' in result:
                    analysis_parts.append(f"=== {agent_key.upper().replace('_', ' ')} ===\n{result['competitive_analysis']}")
                elif 'pricing_analysis' in result:
                    analysis_parts.append(f"=== {agent_key.upper().replace('_', ' ')} ===\n{result['pricing_analysis']}")
                elif 'risk_assessment' in result:
                    analysis_parts.append(f"=== {agent_key.upper().replace('_', ' ')} ===\n{result['risk_assessment']}")
                elif 'behavior_analysis' in result:
                    analysis_parts.append(f"=== {agent_key.upper().replace('_', ' ')} ===\n{result['behavior_analysis']}")

        combined_analysis = "\n\n".join(analysis_parts)

        # Create synthesis prompt
        synthesis_prompt = f"""
        As a senior business consultant, synthesize the following multi-agent analysis for a comprehensive strategic assessment:

        Business Context:
        - Business Type: {original_request.get('business_type', 'Unknown')}
        - Industry: {original_request.get('industry', 'Unknown')}
        - Analysis Scope: {original_request.get('scope', 'comprehensive')}

        Agent Analysis Results:
        {combined_analysis}

        Create a comprehensive executive synthesis including:

        1. EXECUTIVE SUMMARY
        - Key strategic insights and findings
        - Critical opportunities and threats
        - Priority recommendations

        2. INTEGRATED MARKET INTELLIGENCE
        - Market position and competitive dynamics
        - Customer insights and behavior patterns
        - Pricing and revenue opportunities

        3. STRATEGIC RISK AND OPPORTUNITY MATRIX
        - High-impact opportunities to pursue
        - Critical risks requiring attention
        - Risk-adjusted strategic priorities

        4. CROSS-FUNCTIONAL INSIGHTS
        - Connections and patterns across analyses
        - Conflicting findings and resolution
        - Synergistic opportunities

        5. STRATEGIC RECOMMENDATIONS
        - Immediate actions (0-3 months)
        - Medium-term initiatives (3-12 months)
        - Long-term strategic moves (1-3 years)

        6. IMPLEMENTATION ROADMAP
        - Priority sequence and dependencies
        - Resource requirements
        - Success metrics and KPIs

        Focus on actionable, integrated insights that leverage all agent findings.
        """

        synthesis_result = self.bedrock_client.invoke_model(
            model_id="anthropic.claude-3-sonnet-20240229-v1:0",
            prompt=synthesis_prompt,
            max_tokens=2500
        )

        return {
            'success': synthesis_result.get('success', False),
            'executive_synthesis': synthesis_result.get('text', ''),
            'agents_involved': len(results),
            'successful_analyses': sum(1 for r in results.values() if r.get('success')),
            'total_data_sources': sum(
                r.get('data_sources', 0) + r.get('research_sources', 0) 
                for r in results.values() if isinstance(r, dict)
            )
        }

    def _is_workflow_complete(self, workflow: Dict) -> bool:
        """Check if workflow is complete"""
        required_agents = set(workflow['agents_involved'])
        completed_agents = set(workflow['results'].keys())
        return required_agents.issubset(completed_agents)

    def _complete_workflow(self, workflow_id: str):
        """Complete a workflow"""
        if workflow_id in self.active_workflows:
            workflow = self.active_workflows[workflow_id]
            workflow['status'] = 'completed'
            workflow['end_time'] = datetime.now()

            self.completed_workflows[workflow_id] = workflow
            del self.active_workflows[workflow_id]

            logger.info(f"Workflow {workflow_id} completed")

    def get_agent_status(self) -> Dict[str, Any]:
        """Get status of all agents"""
        status = {}
        for agent_key, agent in self.agents.items():
            status[agent_key] = {
                'name': agent.name,
                'status': agent.status.value,
                'performance_metrics': agent.performance_metrics,
                'context_memory_size': len(agent.context_memory),
                'active_tasks': len(agent.active_tasks)
            }

        status['supervisor'] = {
            'active_workflows': len(self.active_workflows),
            'completed_workflows': len(self.completed_workflows)
        }

        return status

    def start_all_agents(self):
        """Start all agents"""
        for agent in self.agents.values():
            agent.start()
        logger.info("All agents started")

    def stop_all_agents(self):
        """Stop all agents"""
        for agent in self.agents.values():
            agent.stop()
        logger.info("All agents stopped")

class MultiAgentSystem:
    """Main multi-agent system orchestrator"""

    def __init__(self):
        # Initialize core components
        self.bedrock_client = BedrockClient()
        self.search_manager = WebSearchManager()
        self.message_bus = MessageBus()

        # Initialize supervisor
        self.supervisor = SupervisorAgent(
            self.bedrock_client,
            self.search_manager,
            self.message_bus
        )

        # System status
        self.is_running = False

        logger.info("Multi-Agent System initialized")

    def start(self):
        """Start the multi-agent system"""
        if self.is_running:
            logger.warning("System is already running")
            return

        try:
            # Start message bus
            self.message_bus.start()

            # Start all agents
            self.supervisor.start_all_agents()

            self.is_running = True
            logger.info("Multi-Agent System started successfully")

        except Exception as e:
            logger.error(f"Failed to start system: {str(e)}")
            raise

    def stop(self):
        """Stop the multi-agent system"""
        if not self.is_running:
            return

        try:
            # Stop all agents
            self.supervisor.stop_all_agents()

            # Stop message bus
            self.message_bus.stop()

            self.is_running = False
            logger.info("Multi-Agent System stopped")

        except Exception as e:
            logger.error(f"Error stopping system: {str(e)}")

    def execute_analysis(self, analysis_request: Dict[str, Any]) -> Dict[str, Any]:
        """Execute comprehensive business analysis"""
        if not self.is_running:
            raise RuntimeError("System is not running. Call start() first.")

        logger.info(f"Executing analysis: {analysis_request.get('business_type', 'Unknown')} in {analysis_request.get('industry', 'Unknown')}")

        try:
            result = self.supervisor.execute_business_analysis(analysis_request)

            logger.info(f"Analysis completed. Workflow ID: {result.get('workflow_id')}")
            return result

        except Exception as e:
            logger.error(f"Analysis execution failed: {str(e)}")
            return {'success': False, 'error': str(e)}

    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status"""
        return {
            'is_running': self.is_running,
            'bedrock_available': self.bedrock_client.bedrock_runtime is not None,
            'search_apis_available': len(self.search_manager.apis),
            'message_bus_running': self.message_bus._running,
            'agent_status': self.supervisor.get_agent_status() if self.is_running else {}
        }

# Example usage and testing functions
def create_sample_analysis_request() -> Dict[str, Any]:
    """Create a sample analysis request for testing"""
    return {
        'business_type': 'SaaS platform',
        'industry': 'software technology',
        'product_category': 'project management software',
        'region': 'North America',
        'customer_type': 'B2B',
        'company_size': 'startup',
        'target_demographic': 'small to medium businesses',
        'market_segment': 'enterprise software',
        'competitors': ['Asana', 'Monday.com', 'Notion', 'Trello'],
        'scope': 'comprehensive',
        'geographic_scope': 'international',
        'questions': [
            'What are the main market opportunities?',
            'How should we price our product?',
            'What are the biggest competitive threats?',
            'What customer behavior trends should we know?'
        ]
    }

def run_sample_analysis():
    """Run a sample analysis to demonstrate the system"""
    print("🚀 Initializing Multi-Agent Business Intelligence System...")

    # Check required environment variables
    required_vars = ['AWS_REGION']
    missing_vars = [var for var in required_vars if not os.getenv(var)]

    if missing_vars:
        print(f"⚠️  Missing environment variables: {', '.join(missing_vars)}")
        print("Please set the required environment variables:")
        print("- AWS_REGION (e.g., us-east-1)")
        print("- SERPAPI_API_KEY (optional, for SerpAPI)")
        print("- SEARCHAPI_API_KEY (optional, for SearchAPI)")
        print("- BRAVE_API_KEY (optional, for Brave Search)")
        return

    # Initialize system
    mas = MultiAgentSystem()

    try:
        # Start system
        print("🔄 Starting multi-agent system...")
        mas.start()

        # Check system status
        status = mas.get_system_status()
        print(f"✅ System Status: {json.dumps(status, indent=2)}")

        # Create and execute sample analysis
        print("\n📊 Creating sample analysis request...")
        request = create_sample_analysis_request()
        print(f"Request: {json.dumps(request, indent=2)}")

        print("\n🧠 Executing multi-agent analysis...")
        result = mas.execute_analysis(request)

        if result.get('success'):
            print("\n✅ Analysis completed successfully!")
            print(f"Workflow ID: {result.get('workflow_id')}")
            print(f"Execution Time: {result.get('execution_time', 0):.2f} seconds")
            print(f"Agents Involved: {result.get('synthesis', {}).get('agents_involved', 0)}")
            print(f"Data Sources: {result.get('synthesis', {}).get('total_data_sources', 0)}")

            print("\n📋 Executive Synthesis:")
            print(result.get('synthesis', {}).get('executive_synthesis', 'No synthesis available'))

            print("\n🔍 Individual Agent Results:")
            for agent, agent_result in result.get('agent_results', {}).items():
                print(f"\n--- {agent.upper().replace('_', ' ')} ---")
                print(f"Success: {agent_result.get('success', False)}")
                if not agent_result.get('success'):
                    print(f"Error: {agent_result.get('error', 'Unknown error')}")
        else:
            print(f"❌ Analysis failed: {result.get('error', 'Unknown error')}")

    except Exception as e:
        print(f"❌ System error: {str(e)}")

    finally:
        # Stop system
        print("\n🛑 Stopping multi-agent system...")
        mas.stop()
        print("✅ System stopped")

if __name__ == "__main__":
    # Set up environment variables notice
    print("="*80)
    print("Multi-Agent Business Intelligence System")
    print("="*80)
    print()
    print("Required Environment Variables:")
    print("- AWS_REGION: AWS region for Bedrock (e.g., 'us-east-1')")
    print()
    print("Optional API Keys (at least one recommended):")
    print("- SERPAPI_API_KEY: For SerpAPI web search")
    print("- SEARCHAPI_API_KEY: For SearchAPI web search") 
    print("- BRAVE_API_KEY: For Brave Search API")
    print()
    print("AWS Credentials:")
    print("- Ensure AWS credentials are configured (IAM role, profile, or env vars)")
    print("- Bedrock access permissions required")
    print()

    # Run sample analysis
    run_sample_analysis()
