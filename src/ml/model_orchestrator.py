"""
Model orchestrator for the AI Learning Path Generator.
Handles interactions with language models and embeddings.
"""
from typing import List, Dict, Any, Optional, Union, TypeVar, Type
import json
import os

# Using Pydantic v1
import pydantic
from pydantic import BaseModel as PydanticBaseModel

# Import from langchain (older version compatible with Pydantic v1)
from langchain.chat_models import ChatOpenAI

# For type hints
T = TypeVar('T', bound='BaseModel')

class BaseModel(PydanticBaseModel):
    """Base model using Pydantic v1."""
    class Config:
        arbitrary_types_allowed = True

# We'll use only OpenAI for now to make the application work
# Both providers will default to using OpenAI

from langchain.prompts import PromptTemplate, ChatPromptTemplate
from langchain.chains import LLMChain

from src.utils.config import (
    OPENAI_API_KEY,
    DEEPSEEK_API_KEY,  # Kept for legacy compatibility
    GOOGLE_API_KEY,
    DEFAULT_PROVIDER,
    DEFAULT_MODEL,
    MAX_TOKENS,
    TEMPERATURE
)

# Import token optimization utilities for cost savings
from src.utils.helpers import optimize_prompt, count_tokens, estimate_api_cost

# Import caching utilities to avoid repeated API calls
from src.utils.cache import cache, cached

# Import observability utilities for LLM monitoring
from src.utils.observability import get_observability_manager, estimate_cost

from src.direct_openai import generate_completion

class ModelOrchestrator:
    """
    Manages AI model interactions with RAG capabilities.
    """
    def __init__(self, api_key: Optional[str] = None, provider: Optional[str] = None):
        print("--- ModelOrchestrator.__init__ started ---")
        """
        Initialize the model orchestrator with RAG capabilities.
        
        Args:
            api_key: Optional API key (if not provided, will use from environment)
            provider: Optional provider name ('openai' or 'deepseek')
        """
        self.provider = provider.lower() if provider else DEFAULT_PROVIDER
        self.context = []
        self.goal = None
        self.planning_enabled = True
        self.memory = []
        
        # Set up API key based on selected provider
        if self.provider == 'openai':
            # Use provided key only if it doesn't look like a Google key (safety check)
            if api_key and api_key.startswith("AIza"):
                 print(f"--- ModelOrchestrator.__init__: WARNING: Provider is OpenAI but provided key looks like a Google key. Using environment key instead. ---")
                 self.api_key = OPENAI_API_KEY
            else:
                 self.api_key = api_key or OPENAI_API_KEY
            
            if not self.api_key:
                raise ValueError("OpenAI API key is required. Please provide it or set the OPENAI_API_KEY environment variable.")
            
            print("--- ModelOrchestrator.__init__: OpenAI provider selected ---")
        elif self.provider == 'google':
            # Use provided key only if it doesn't look like an OpenAI key (safety check)
            if api_key and api_key.startswith("sk-"):
                 print(f"--- ModelOrchestrator.__init__: WARNING: Provider is Google but provided key looks like an OpenAI key. Using environment key instead. ---")
                 self.api_key = GOOGLE_API_KEY
            else:
                 self.api_key = api_key or GOOGLE_API_KEY
                 
            if not self.api_key:
                raise ValueError("Google API key is required. Please provide it or set the GOOGLE_API_KEY environment variable.")
            print("--- ModelOrchestrator.__init__: Google provider selected ---")
        # Only OpenAI, DeepSeek, and Google providers are supported now
        else:
            raise ValueError(f"Unsupported provider: {self.provider}. Use 'openai', 'deepseek', or 'google'.")
            
        # Track current model name
        self.model_name = DEFAULT_MODEL
        
        # Initialize observability manager
        self.obs_manager = get_observability_manager()

        # Override default model if provider is selected but no specific model is given
        if self.provider == 'google' and self.model_name == DEFAULT_MODEL:
            self.model_name = "gemini-flash-latest"  # Use confirmed available alias
        elif self.provider == 'deepseek' and self.model_name == DEFAULT_MODEL:
            self.model_name = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

        print("--- ModelOrchestrator.__init__ finished (LLM clients NOT initialized) ---")
    
    def init_language_model(self, model_name: Optional[str] = None, temperature: Optional[float] = None):
        print(f"--- ModelOrchestrator.init_language_model started (provider: {self.provider}, model: {model_name or self.model_name}) ---")
        """
        Initialize or switch the language model.
        
        Args:
            model_name: Name of the model to use
            temperature: Temperature setting for the model
        """
        # Update model name if provided
        if model_name:
            self.model_name = model_name
            
        temp = temperature if temperature is not None else TEMPERATURE
            
        # Initialize based on provider
        try:
            if self.provider == 'openai':
                print(f"--- ModelOrchestrator.init_language_model: Initializing ChatOpenAI for {self.provider} ---")
                # Initialize with explicit client for better compatibility
                from openai import OpenAI as OpenAIClient
                client = OpenAIClient(api_key=self.api_key)
                self.llm = ChatOpenAI(
                    client=client,
                    model=self.model_name,
                    temperature=temp,
                    max_tokens=MAX_TOKENS,
                )
                print(f"--- ModelOrchestrator.init_language_model: ChatOpenAI for {self.provider} initialized ---")
            elif self.provider == 'deepseek':
                print(f"--- ModelOrchestrator.init_language_model: Initializing ChatOpenAI for {self.provider} ---")
                # Fallback to OpenAI
                print("Using OpenAI as fallback for DeepSeek")
                from openai import OpenAI as OpenAIClient
                client = OpenAIClient(api_key=OPENAI_API_KEY)
                self.llm = ChatOpenAI(
                    client=client,
                    model=DEFAULT_MODEL,
                    temperature=temp,
                    max_tokens=MAX_TOKENS,
                )
            elif self.provider == 'google':
                print(f"--- ModelOrchestrator.init_language_model: Initializing Google Gemini for {self.provider} (Direct API Mode) ---")
                # Ensure we have a valid Google model name
                if not self.model_name or self.model_name == "default":
                    self.model_name = "gemini-flash-latest"
                self.llm = None  # No LangChain instance needed for direct mode
                print(f"--- ModelOrchestrator.init_language_model: Google Gemini direct mode initialized with model: {self.model_name} ---")
            # OpenAI is the primary provider now
        except Exception as e:
            print(f"Error initializing language model: {str(e)}")
            raise
    
    def switch_provider(self, provider: str, api_key: Optional[str] = None, model_name: Optional[str] = None):
        """
        Switch between AI providers.
        
        Args:
            provider: The provider to switch to ('openai' or 'deepseek')
            api_key: Optional API key for the provider
            model_name: Optional model name to use
            
        Returns:
            str: Status message indicating the provider and model in use
        """
        try:
            self.provider = provider.lower()
            
            # Update API key if provided
            if api_key:
                self.api_key = api_key
            elif self.provider == 'openai':
                self.api_key = OPENAI_API_KEY
            elif self.provider == 'deepseek':
                self.api_key = DEEPSEEK_API_KEY
            elif self.provider == 'google':
                self.api_key = GOOGLE_API_KEY
            # OpenAI is the primary provider now
            else:
                raise ValueError(f"Unsupported provider: {provider}. Use 'openai', 'deepseek', or 'google'.")
                
            # Update model name if provided
            if model_name:
                self.model_name = model_name
                
            # Re-initialize the language model
            self.init_language_model()
            
            return f"Switched to {self.provider} provider with model {self.model_name}"
            
        except Exception as e:
            error_msg = f"Error switching to provider {provider}: {str(e)}"
            print(error_msg)
            # Try to fallback to a working provider
            if self.provider != 'openai':
                print("Falling back to OpenAI provider")
                return self.switch_provider('openai', OPENAI_API_KEY, model_name or DEFAULT_MODEL)
            raise ValueError(error_msg) from e
    
    def generate_response(
        self, 
        prompt: str, 
        relevant_documents: Optional[List[str]] = None,
        temperature: Optional[float] = None,
        use_cache: bool = True  # NEW: Enable caching by default
    ) -> str:
        """
        Generate a text response from the language model.
        
        Args:
            prompt: The prompt for the model
            relevant_documents: Optional list of relevant documents to add context
            temperature: Optional override for model temperature
            use_cache: Whether to use cached responses (default: True)
            
        Returns:
            The generated response as a string
        """
        # Check cache first to save money! [SAVED]
        if use_cache:
            cache_key = cache.cache_key(
                "response",
                prompt[:200],  # First 200 chars of prompt
                str(relevant_documents)[:100] if relevant_documents else "",
                self.model_name,
                temperature or TEMPERATURE
            )
            
            cached_response = cache.get(cache_key)
            if cached_response:
                print("[SAVED] Using cached response - $0.00 cost!")
                return cached_response
        
        # Optimize prompt to reduce token usage and save money! [SAVED]
        full_prompt = optimize_prompt(prompt, relevant_documents, max_tokens=4000)
        
        # Log token count and estimated cost for monitoring
        input_token_count = count_tokens(full_prompt, self.model_name)
        estimated_input_cost = estimate_api_cost(input_token_count, self.model_name)
        print(f"COST: Token count: {input_token_count} (~${estimated_input_cost:.4f} input cost)")
        
        try:
            # Set up the temperature
            temp = temperature if temperature is not None else TEMPERATURE
            
            print(f"DEBUG: About to make {self.provider} API call...")
            
            import time
            
            try:
                start_time = time.time()
                print(f"DEBUG: Using model: {self.model_name}")
                print(f"DEBUG: Prompt length: {len(full_prompt)} chars")
                
                # Check provider
                if self.provider == 'openai':
                    response_text = generate_completion(
                        prompt=full_prompt,
                        system_message="You are an expert educational AI assistant that specializes in creating personalized learning paths.",
                        model=self.model_name,
                        temperature=temp,
                        max_tokens=MAX_TOKENS,
                        timeout=120
                    )
                elif self.provider == 'google':
                    response_text = self._google_completion(full_prompt, temp, json_mode=False)
                else:
                    # Fallback to OpenAI if provider unknown
                    response_text = generate_completion(
                        prompt=full_prompt,
                        system_message="You are an expert AI assistant.",
                        model=DEFAULT_MODEL,
                        temperature=temp,
                        max_tokens=MAX_TOKENS
                    )
                
                latency_ms = (time.time() - start_time) * 1000
                print(f"DEBUG: API call completed in {latency_ms:.2f}ms")
                
                # Estimate output tokens and total cost
                output_token_count = count_tokens(response_text, self.model_name) if response_text else 0
                total_cost = estimate_cost(self.model_name, input_token_count, output_token_count)
                
                # Log to observability platform (LangSmith + W&B)
                self.obs_manager.log_llm_call(
                    prompt=full_prompt,
                    response=response_text,
                    model=self.model_name,
                    metadata={
                        "temperature": temp,
                        "max_tokens": MAX_TOKENS,
                        "provider": self.provider,
                        "cached": False
                    },
                    latency_ms=latency_ms,
                    token_count=input_token_count + output_token_count,
                    cost=total_cost
                )
                
                # Cache the response for future use (save money!)
                if use_cache and response_text:
                    cache.set(cache_key, response_text, ttl=86400)  # Cache for 24 hours
                
                return response_text
                
            except Exception as e:
                print(f"DEBUG: API call failed: {str(e)}")
                raise
            
        except Exception as e:
            error_msg = f"Error generating response: {str(e)}"
            print(error_msg)
            # Try to extract more detailed error information
            try:
                import traceback
                error_traceback = traceback.format_exc()
                print(f"Error traceback:\n{error_traceback}")
                
                # Check if it's an OpenAI API error
                if hasattr(e, 'response') and hasattr(e.response, 'json'):
                    error_data = e.response.json()
                    print(f"OpenAI API Error: {error_data}")
                    error_msg += f"\nAPI Error: {error_data.get('error', {}).get('message', str(e))}"
                
            except Exception as inner_e:
                print(f"Error while processing error: {str(inner_e)}")
            
            raise ValueError(error_msg) from e
    
    def generate_response_stream(
        self, 
        prompt: str, 
        relevant_documents: Optional[List[str]] = None,
        temperature: Optional[float] = None,
    ):
        """
        Generate streaming response for real-time output.
        
        Why streaming:
        - Users see progress immediately
        - Perceived performance is better
        - Same cost as regular response!
        - Better UX = happier users
        
        Args:
            prompt: The prompt for the model
            relevant_documents: Optional list of relevant documents to add context
            temperature: Optional override for model temperature
        
        Yields:
            Chunks of response text as they arrive
        """
        # Optimize prompt to reduce costs
        full_prompt = optimize_prompt(prompt, relevant_documents, max_tokens=4000)
        
        # Log token count
        token_count = count_tokens(full_prompt, self.model_name)
        estimated_cost = estimate_api_cost(token_count, self.model_name)
        print(f"[SAVED] Streaming - Token count: {token_count} (~${estimated_cost:.4f} input cost)")
        
        temp = temperature if temperature is not None else TEMPERATURE
        
        try:
            # We don't have a direct streaming implementation yet, so we'll just yield the whole response at once
            response = self.generate_response(full_prompt, temperature=temp, use_cache=False)
            yield response
        except Exception as e:
            print(f"Streaming error: {str(e)}")
            yield f"Error: {str(e)}"
    
    def generate_structured_response(
        self,
        prompt: str,
        output_schema: str,
        relevant_documents: Optional[List[str]] = None,
        temperature: Optional[float] = None,
        use_cache: bool = True  # NEW: Enable caching by default
    ) -> str:
        """
        Generate a structured response that follows a specific schema.
        
        Args:
            prompt: The prompt for the model
            output_schema: The schema instructions for the output
            relevant_documents: Optional list of relevant documents to add context
            temperature: Optional override for model temperature
            use_cache: Whether to use cached responses (default: True)
            
        Returns:
            The generated response as a JSON string
        """
        # Check cache first to save money! [SAVED]
        if use_cache:
            cache_key = cache.cache_key(
                "structured",
                prompt[:200],  # First 200 chars of prompt
                output_schema[:100],  # First 100 chars of schema
                str(relevant_documents)[:100] if relevant_documents else "",
                self.model_name,
                temperature or 0.2
            )
            
            cached_response = cache.get(cache_key)
            if cached_response:
                print("[SAVED] Using cached structured response - $0.00 cost!")
                return cached_response
        # Determine if this is a learning path generation
        is_learning_path = 'LearningPath'.lower() in output_schema.lower() or 'milestone' in output_schema.lower()
        
        # Prepare the prompt with schema instructions and emphasize required fields
        required_fields_reminder = ""
        if is_learning_path:
            required_fields_reminder = """
            IMPORTANT: Your response MUST include ALL of these required fields:
            - title: String title of the learning path
            - description: Detailed description of the learning path
            - topic: Main topic of study
            - expertise_level: Starting expertise level
            - learning_style: Preferred learning style
            - time_commitment: Weekly time commitment
            - duration_weeks: Total duration in weeks (integer)
            - goals: List of learning goals and objectives
            - milestones: List of learning milestones
            - prerequisites: List of prerequisites for this path
            - total_hours: Total estimated hours (integer)
            
            For each milestone, you MUST include:
            - title: Short title for the milestone
            - description: Detailed description
            - estimated_hours: Estimated hours to complete (integer)
            - resources: List of recommended learning resources
            - skills_gained: List of skills gained after completion
            """
        
        schema_prompt = f"""
        {prompt}
        
        Your response should follow this schema format:
        {output_schema}
        
        {required_fields_reminder}
        
        Please provide a valid JSON response that strictly follows this schema.
        Do not include any explanatory text outside the JSON structure.
        """
        
        # Optimize prompt with context to reduce token usage [SAVED]
        full_prompt = optimize_prompt(schema_prompt, relevant_documents, max_tokens=6000)
        
        # Log token count and estimated cost
        token_count = count_tokens(full_prompt, self.model_name)
        estimated_cost = estimate_api_cost(token_count, self.model_name)
        print(f"[SAVED] Structured response - Token count: {token_count} (~${estimated_cost:.4f} input cost)")
        
        # Set up the temperature - lower for structured outputs
        temp = temperature if temperature is not None else 0.2
        
        # Use our direct implementation that bypasses the client library
        import time
        import requests
        import traceback
        response_text = None
        
        try:
            start_time = time.time()
            print(f"DEBUG: Generating structured response using provider: {self.provider}, model: {self.model_name}")
            print(f"DEBUG: Prompt length: {len(full_prompt)} chars")
            
            # Print the first 200 chars of the prompt for debugging
            print(f"DEBUG: Prompt preview: {full_prompt[:200]}...")
            
            # Print API key details for debugging (safely)
            if self.provider == 'openai':
                api_key = OPENAI_API_KEY
                if api_key:
                    print(f"DEBUG: Using OpenAI API key starting with: {api_key[:5]}{'*' * 10}")
                else:
                    print("DEBUG: WARNING - No OpenAI API key found!")
                    
            elif self.provider == 'deepseek':
                api_key = DEEPSEEK_API_KEY
                if api_key:
                    print(f"DEBUG: Using DeepSeek API key starting with: {api_key[:5]}{'*' * 10}")
                else:
                    print("DEBUG: WARNING - No DeepSeek API key found!")
                    
            # OpenAI is the primary provider now
            
            if self.provider == 'openai':
                print("Attempting to generate OpenAI completion...")
                response_text = generate_completion(
                    prompt=full_prompt,
                    system_message="You are an expert AI assistant that specializes in generating structured responses following specified schemas. Always include all required fields in your JSON response.",
                    model=self.model_name,
                    temperature=temp,
                    max_tokens=MAX_TOKENS,
                    timeout=300  # Increase timeout for reliability
                )
                print(f"Successfully generated completion with {len(response_text) if response_text else 0} characters")
            elif self.provider == 'google':
                print("Attempting to generate Google (Gemini) completion via Direct API...")
                # Use the direct manual API fallback for reliability
                response_text = self._google_completion(full_prompt, temp, json_mode=True)
                print(f"Successfully generated Gemini completion with {len(response_text) if response_text else 0} characters")
            elif self.provider == 'deepseek':
                response_text = self._deepseek_completion(
                    full_prompt,
                    temp,
                    system_message="You are an expert AI assistant that specializes in generating structured responses following specified schemas. Always include all required fields in your JSON response."
                )
            # OpenAI is the primary provider now
            else:
                raise ValueError(f"Unknown provider: {self.provider}")
                
            print(f"DEBUG: API call completed in {time.time() - start_time:.2f} seconds")
            if not response_text:
                print("DEBUG: WARNING - Received empty response from API")
                if is_learning_path:
                    return self._create_fallback_learning_path()
                else:
                    return json.dumps({
                        "summary": "Sorry, I encountered an empty response from the AI.",
                        "key_concepts": ["Empty response error"],
                        "learning_path": ["Please try again"]
                    })

            # Clean response text to improve parsing
            clean_text = response_text.strip()
            
            # Validate JSON
            try:
                # First attempt: find JSON in markdown backticks
                json_str = clean_text
                if "```json" in clean_text:
                    json_str = clean_text.split("```json")[1].split("```")[0].strip()
                elif "```" in clean_text:
                    json_str = clean_text.split("```")[1].split("```")[0].strip()
                
                # Use strict=False to handle unescaped control characters within strings (like newlines)
                data = json.loads(json_str, strict=False)
            except Exception as e:
                print(f"DEBUG: Initial JSON parsing failed: {e}. Trying repair...")
                try:
                    # Repair: Strip everything before first '{' and after last '}'
                    repair_str = response_text
                    if "{" in repair_str:
                        repair_str = "{" + repair_str.split("{", 1)[1]
                    if "}" in repair_str:
                        repair_str = repair_str.rsplit("}", 1)[0] + "}"
                    
                    data = json.loads(repair_str, strict=False)
                except Exception as e2:
                    print(f"DEBUG: JSON repair failed: {e2}. Attempting character replacement...")
                    try:
                        # Final ditch: replace literal newlines that might be breaking JSON
                        fixed_str = repair_str.replace('\n', ' ').replace('\r', ' ')
                        data = json.loads(fixed_str, strict=False)
                    except Exception:
                        print(f"DEBUG: ALL JSON parsing attempts failed. Raw response snippet: {response_text[:200]}...")
                        if is_learning_path:
                            return self._create_fallback_learning_path()
                        raise e2

            # If expecting a learning path but received a list or wrong type, fallback
            if is_learning_path and not isinstance(data, dict):
                print("DEBUG: Expected learning path dict but received different type.")
                return self._create_fallback_learning_path()

            # For learning paths, validate and fix missing fields
            if is_learning_path:
                required_fields = [
                    'title', 'description', 'topic', 'expertise_level', 
                    'learning_style', 'time_commitment', 'duration_weeks', 
                    'goals', 'milestones', 'prerequisites', 'total_hours'
                ]
                
                # Fix missing top-level fields
                for field in required_fields:
                    if field not in data:
                        if field == 'title': data['title'] = "Learning Path"
                        elif field == 'description': data['description'] = "Curriculum generated for your request."
                        elif field == 'topic': data['topic'] = "Selected Topic"
                        elif field == 'expertise_level': data['expertise_level'] = "beginner"
                        elif field == 'learning_style': data['learning_style'] = "logical"
                        elif field == 'time_commitment': data['time_commitment'] = "moderate"
                        elif field == 'duration_weeks': data['duration_weeks'] = 4
                        elif field == 'goals': data['goals'] = ["Learn foundational concepts"]
                        elif field == 'milestones': data['milestones'] = []
                        elif field == 'prerequisites': data['prerequisites'] = []
                        elif field == 'total_hours': data['total_hours'] = 20
                
                # Ensure at least one milestone
                if not data.get('milestones'):
                    data['milestones'] = [{
                        'title': 'Introduction',
                        'description': 'Foundational overview.',
                        'estimated_hours': 5,
                        'content': 'Learning materials will appear here.',
                        'resources': [],
                        'skills_gained': ['Basic understanding']
                    }]
                
                # Fix missing milestone fields
                milestone_required = ['title', 'description', 'estimated_hours', 'content', 'resources', 'skills_gained']
                for m in data['milestones']:
                    for field in milestone_required:
                        if field not in m:
                            if field == 'title': m['title'] = 'Milestone'
                            elif field == 'description': m['description'] = 'Key learning step.'
                            elif field == 'estimated_hours': m['estimated_hours'] = 5
                            elif field == 'content': m['content'] = m.get('description', 'Detailed notes...')
                            elif field == 'resources': m['resources'] = []
                            elif field == 'skills_gained': m['skills_gained'] = []
            
            # For lessons, validate and fix missing fields
            is_lesson = 'sections' in data or 'generate_lesson' in prompt.lower()
            if is_lesson and isinstance(data, dict):
                if 'title' not in data or not data['title']:
                    data['title'] = "Lesson Topic"
                if 'description' not in data or not data['description']:
                    data['description'] = f"Let's explore {data['title']} together."
                if 'sections' not in data or not isinstance(data['sections'], list):
                    data['sections'] = []
                
                # Ensure at least one section
                if not data['sections']:
                    data['sections'] = [{
                        "title": "Introduction",
                        "content": "Lesson content is being prepared...",
                        "examples": [],
                        "questions": []
                    }]
            
            # Cache the successful response
            json_result = json.dumps(data)
            if use_cache:
                cache.set(cache_key, json_result, ttl=86400)
            
            return json_result

        except Exception as e:
            print(f"DEBUG: Structured response generation failed: {str(e)}")
            import traceback
            print(traceback.format_exc())
            if is_learning_path:
                # Try to extract topic from prompt if possible
                topic_guess = "Your Requested Topic"
                if "Topic:" in prompt:
                    parts = prompt.split("Topic:")
                    if len(parts) > 1:
                        topic_guess = parts[1].split("\n")[0].strip()
                return self._create_fallback_learning_path(topic=topic_guess)
            else:
                return json.dumps({
                    "summary": f"An error occurred: {str(e)}",
                    "key_concepts": ["Error processing request"],
                    "learning_path": ["Try asking again"]
                })
    
    def _deepseek_completion(self, prompt: str, temperature: float, system_message: str = None):
        """Call DeepSeek API for chat completion.
        
        The helper explicitly adds a **system** message reminding the model to comply with the
        schema and strictly return JSON. We have observed that without this guard-rail the
        DeepSeek model occasionally omits required fields which later causes Pydantic
        validation failures. Passing a clear system prompt greatly increases response
        reliability.
        """
        import requests, traceback, json, time
        
        api_key = DEEPSEEK_API_KEY
        url = "https://api.deepseek.com/v1/chat/completions"
        
        system_msg = (
            system_message
            or "You are an expert AI assistant that MUST output ONLY valid JSON strictly "
                "following the user's schema instructions. Do not add any commentary, markdown "
                "code fences or explanations."
        )
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        
        payload_base = {
            "model": self.model_name if hasattr(self, "model_name") else "deepseek-chat",
            "temperature": temperature or 0.2,
            "max_tokens": MAX_TOKENS,
        }
        
        def _post(messages):
            start = time.time()
            pl = {**payload_base, "messages": messages}
            print(
                f"DEBUG: DeepSeek request with {len(json.dumps(pl))} chars payload, "
                f"messages={len(messages)}"
            )
            resp = requests.post(url, headers=headers, json=pl, timeout=150)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            print(
                f"DEBUG: DeepSeek response in {time.time()-start:.2f}s with "
                f"{len(content)} chars"
            )
            return content
        
        try:
            # 1st attempt – full prompt
            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt},
            ]
            response_text = _post(messages)
            
            # Quick JSON sanity check; if it fails we'll retry with a reduced prompt.
            try:
                json.loads(response_text.strip("`"))
                return response_text
            except Exception:
                print("DEBUG: DeepSeek response not valid JSON, retrying with simplified instructions...")
            
            # 2nd attempt – simplified prompt focusing on schema only
            simple_prompt = (
                "Provide ONLY the JSON that matches the schema. Do not wrap it in anything."\
            )
            messages_retry = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt + "\n\n" + simple_prompt},
            ]
            return _post(messages_retry)
        except Exception as e:
            print(f"DEBUG: DeepSeek API call failed: {str(e)}")
            print(traceback.format_exc())
            raise

    def _google_completion(self, prompt: str, temperature: float, json_mode: bool = False):
        """Simple direct fallback for Google Gemini API with retry logic."""
        import requests, json, time, random
        api_key = self.api_key
        model_name = self.model_name or "gemini-flash-latest"
        # Using v1beta for broader compatibility with modern models
        # Handle models/ prefix if present
        clean_model_name = model_name
        if model_name.startswith("models/"):
            clean_model_name = model_name.replace("models/", "")
            
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_model_name}:generateContent?key={api_key}"
        
        headers = {"Content-Type": "application/json"}
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature or 0.2,
                "maxOutputTokens": 8192
            }
        }
        
        if json_mode:
            payload["systemInstruction"] = {
                "parts": [{"text": "You are an expert educational AI. Output ONLY valid JSON matching the schema exactly. No markdown, no extra text."}]
            }
            payload["generationConfig"]["responseMimeType"] = "application/json"
        else:
            payload["systemInstruction"] = {
                "parts": [{"text": "You are an expert educational AI assistant."}]
            }
        
        max_retries = 5 # Increased retries
        base_delay = 3 # Increased base delay for 429s
        
        for attempt in range(max_retries + 1):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=120)
                
                # Check for rate limiting or service unavailable
                if resp.status_code in [429, 503, 504]:
                    if attempt < max_retries:
                        # Add even longer backoff for 429 to satisfy free tier limits
                        backoff_factor = 5 if resp.status_code == 429 else 2
                        delay = base_delay * (backoff_factor ** attempt) + random.uniform(2, 5)
                        print(f"DEBUG: Gemini API returned {resp.status_code}. Retrying in {delay:.2f}s (Attempt {attempt + 1}/{max_retries})...")
                        time.sleep(delay)
                        continue
                
                if resp.status_code != 200:
                    print(f"DEBUG: Gemini API error {resp.status_code}: {resp.text}")
                
                resp.raise_for_status()
                data = resp.json()
                return data['candidates'][0]['content']['parts'][0]['text']
                
            except Exception as e:
                if attempt < max_retries and not isinstance(e, requests.exceptions.HTTPError):
                     # For connection errors or other non-HTTP errors, also retry
                     delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
                     print(f"DEBUG: Gemini API connection error: {str(e)}. Retrying in {delay:.2f}s...")
                     time.sleep(delay)
                     continue
                
                print(f"DEBUG: Gemini manual API call failed after {attempt + 1} attempts: {e}")
                raise

    def _create_fallback_learning_path(self, topic="Your Selected Topic"):
        """
        Create a fallback learning path with dynamic topic if provided.
        """
        import datetime
        import uuid
        import json
        fallback_path = {
            "id": str(uuid.uuid4()),
            "title": f"Structured {topic} Curriculum",
            "description": f"A comprehensive curriculum generated to help you master the fundamentals of {topic}. This path is optimized for rapid skill acquisition.",
            "topic": topic,
            "expertise_level": "beginner",
            "learning_style": "visual", 
            "time_commitment": "5-10 hours/week",
            "duration_weeks": 4,
            "goals": ["Master core fundamentals", "Implement practical projects", "Path to professional competency"],
            "prerequisites": ["Basic analytical thinking"],
            "total_hours": 40,
            "milestones": [
                {
                    "title": "Week 1: Foundational Principles",
                    "description": "Mastering the fundamental building blocks and core terminology.",
                    "estimated_hours": 8,
                    "content": "### Getting Started\nFocus on understanding the primary concepts. Every great skill starts with a solid foundation. Focus on the 'why' before the 'how'.",
                    "subtopics": ["Core Definitions", "Historical Context", "System Overview"],
                    "resources": [
                        {"type": "article", "url": "https://www.google.com/search?q=foundational+concepts+guide", "description": "Core Concepts Guide"}
                    ],
                    "skills_gained": ["Conceptual awareness", "Terminology mastery"],
                    "interactive_exercises": ["Concept mapping", "Glossary creation"]
                },
                {
                    "title": "Week 2: Intermediate Implementation",
                    "description": "Moving from theory to practice with hands-on exercises.",
                    "estimated_hours": 10,
                    "content": "### Practical Application\nNow that you have the basics, start building small examples. Consistency is key to mastery.",
                    "subtopics": ["Common Design Patterns", "Tooling Setup", "Basic Implementation"],
                    "resources": [
                        {"type": "tutorial", "url": "https://www.google.com/search?q=practical+implementation+guide", "description": "Hands-on Tutorial"}
                    ],
                    "skills_gained": ["Practical implementation", "Basic troubleshooting"],
                    "interactive_exercises": ["First project setup", "Code-along session"]
                }
            ],
            "prerequisites": ["General interest in the topic"],
            "total_hours": 18
        }
        return json.dumps(fallback_path)
    def analyze_difficulty(self, content: str) -> float:
        """
        Analyze the difficulty level of educational content.
        
        Args:
            content: The content to analyze
            
        Returns:
            Difficulty score between 0 (easiest) and 1 (hardest)
        """
        prompt = f"""
        Analyze the following educational content and rate its difficulty level on a scale from 0 to 1,
        where 0 is very basic (elementary level) and 1 is extremely advanced (expert/PhD level).
        
        Content:
        {content[:1000]}...
        
        Consider factors like:
        - Technical vocabulary and jargon
        - Complexity of concepts
        - Prerequisites required to understand
        - Density of information
        
        Return only a numeric score between 0 and 1 with up to 2 decimal places.
        """
        
        response = self.generate_response(prompt, temperature=0.1)
        
        # Extract the numeric score
        try:
            # Look for patterns like "0.75" or "Difficulty: 0.75"
            import re
            matches = re.findall(r"([0-9]\.[0-9]{1,2})", response)
            if matches:
                score = float(matches[0])
                return max(0.0, min(1.0, score))  # Ensure between 0 and 1
            
            # If no decimal found, look for whole numbers
            matches = re.findall(r"^([0-9])$", response)
            if matches:
                score = float(matches[0])
                return max(0.0, min(1.0, score))  # Ensure between 0 and 1
                
            return 0.5  # Default to middle difficulty
        except Exception:
            return 0.5  # Default to middle difficulty
    
    def generate_resource_recommendations(
        self,
        topic: str,
        learning_style: str,
        expertise_level: str,
        count: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Generate tailored resource recommendations for a topic.
        
        Args:
            topic: The topic to find resources for
            learning_style: Preferred learning style
            expertise_level: User's expertise level
            count: Number of resources to recommend
            
        Returns:
            List of resource dictionaries
        """
        prompt = f"""
        Generate {count} learning resources for someone studying {topic}.
        
        Their learning style is {learning_style} and their expertise level is {expertise_level}.
        
        IMPORTANT: All resources MUST be in English only. Do not include resources in Portuguese, Spanish, or any other language.
        
        For each resource, include:
        1. Title (in English)
        2. Type (video, article, book, interactive, course, documentation, podcast, project)
        3. Description (1-2 sentences in English)
        4. Difficulty level (beginner, intermediate, advanced, expert)
        5. Estimated time to complete (in minutes or hours)
        6. URL (create a realistic but fictional URL if needed)
        
        Provide the response as a JSON array of resource objects. All text fields must be in English.
        """
        
        response = self.generate_structured_response(
            prompt=prompt,
            output_schema="""
            [
              {
                "title": "string",
                "type": "string",
                "description": "string",
                "difficulty": "string",
                "time_estimate": "string", 
                "url": "string"
              }
            ]
            """,
            temperature=0.7
        )
        
        try:
            resources = json.loads(response)
            return resources
        except Exception:
            # Fallback to empty list on parsing error
            return []
    
    def generate_path(self, topic: str, expertise_level: str, learning_style: str, context: List[str] = None) -> str:
        """
        Generate a learning path based on user preferences and context using RAG.
        
        Args:
            topic: The learning topic
            expertise_level: User's expertise level
            learning_style: User's preferred learning style
            context: Optional context to consider
            
        Returns:
            Generated learning path
        """
        # Combine provided context with stored context
        full_context = self.context + (context or [])
        
        # Plan if planning is enabled
        if self.planning_enabled and hasattr(self, '_plan_path_generation'):
            self._plan_path_generation(topic, expertise_level, learning_style, full_context)
        
        # Generate path with context
        prompt = f"""Generate a learning path for the following topic:
        
        Topic: {topic}
        Expertise Level: {expertise_level}
        Learning Style: {learning_style}
        
        Context:
        {' '.join(full_context)}
        
        Previous answers:
        {' '.join(self.memory)}
        
        Generate a structured learning path with milestones and resources.
        """
        
        path = self._generate_text(prompt)
        
        # Store path in memory
        self.memory.append(f"Generated path for {topic} with {expertise_level} level and {learning_style} style")
        
        return path
    
    def generate_answer(self, question: str, context: Optional[List[str]] = None, temperature: Optional[float] = None) -> str:
        """
        Generate an answer to a question using RAG and agentic behavior.
        
        Args:
            question: The question to answer
            context: Optional context to consider
            temperature: Optional temperature for response generation
            
        Returns:
            Generated answer
        """
        # Combine provided context with stored context
        full_context = self.context + (context or [])
        
        # Plan if planning is enabled
        if self.planning_enabled and hasattr(self, '_plan_answer_generation'):
            self._plan_answer_generation(question, full_context)
        
        # Generate answer with context
        prompt = f"""Answer the following question based on the provided context:
        
        Context:
        {' '.join(full_context)}
        
        Question: {question}"""
        
        # Store question in memory
        self.memory.append(f"Question: {question}")
        
        # Generate and return the answer
        return self.generate_response(prompt, relevant_documents=full_context, temperature=temperature)
    
    def _plan_answer_generation(self, question: str, context: List[str]) -> None:
        """
        Plan the answer generation process.
        
        Args:
            question: The question to answer
            context: Context information
        """
        # Analyze the question to determine the best approach
        question_lower = question.lower()
        
        # Determine if we need more context
        if len(context) < 2 and not any(keyword in question_lower for keyword in ["what", "how", "why", "when", "where", "who"]):
            self.context.append("Need more context for this question")
            
        # Determine the type of question
        if "how" in question_lower:
            self.context.append("This is a procedural question")
        elif "why" in question_lower:
            self.context.append("This is an explanatory question")
        elif "what" in question_lower:
            self.context.append("This is a definitional question")
        elif "compare" in question_lower or "difference" in question_lower:
            self.context.append("This is a comparative question")
            
    def _plan_path_generation(self, topic: str, expertise_level: str, learning_style: str, context: List[str]) -> None:
        """
        Plan the learning path generation process.
        
        Args:
            topic: The learning topic
            expertise_level: User's expertise level
            learning_style: User's preferred learning style
            context: Context information
        """
        # Determine the appropriate depth and breadth based on expertise level
        if expertise_level == "beginner":
            self.context.append("Focus on fundamentals and basic concepts")
        elif expertise_level == "intermediate":
            self.context.append("Include practical applications and case studies")
        elif expertise_level == "advanced":
            self.context.append("Include advanced techniques and research papers")
            
        # Adjust for learning style
        if learning_style == "visual":
            self.context.append("Prioritize video resources and diagrams")
        elif learning_style == "auditory":
            self.context.append("Prioritize podcasts and audio lectures")
        elif learning_style == "reading":
            self.context.append("Prioritize books and articles")
        elif learning_style == "kinesthetic":
            self.context.append("Prioritize hands-on projects and exercises")
