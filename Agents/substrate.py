from azure.identity import CertificateCredential, AzureCliCredential
from azure.keyvault.secrets import SecretClient
import json
import os
import requests
import ratelimit
from datetime import datetime, timedelta
import base64
from pathlib import Path
from cryptography.hazmat.primitives.serialization import pkcs12, Encoding, PrivateFormat, NoEncryption
from cryptography.hazmat.backends import default_backend
import ratelimit


# based on guidance from Substrate office hours team
DEFAULT_RATE_LIMIT_CONFIG = {
    "default": {
        "calls": 5,
        "period": int(1 * 60) # 1 minute
    },
    "dev": {
        "calls": 1000, # high dummy value
        "period": int(1 * 60)
    },
}

class SubstrateRateLimitError(Exception):
    pass

def check_ok(response):
    if response.ok:
        return True
    # based on https://msasg.visualstudio.com/DefaultCollection/QAS/_wiki/wikis/QAS.wiki/144521/Best-Practices-When-Calling-LLM-API
    retry_codes = set([408, 429, 500, 503])
    if response.status_code in retry_codes:
        raise SubstrateRateLimitError(f"Code {response.status_code} -- treat as rate limit")
    raise ValueError(response.json())

def check_rate_limit(response):
    response = response.json()
    if "error" in response and response["error"].get("type", None) == "too_many_requests":
        # only one that we actually care to handle -- by trying to sleep
        raise SubstrateRateLimitError("too many requests")


ENDPOINTS = {
    "completion": "https://fe-26.qas.bing.net/completions",
    "chat": "https://fe-26.qas.bing.net/chat/completions",
    "reasoning": "https://fe-26.qas.bing.net/reasoning/completions",
    "embedding": "https://fe-26.qas.bing.net/sdf/embeddings",
}

CHAT_MODELS = {
# GPT-3.5 models
"dev-chat-completion-gpt-35-turbo",
"dev-chat-completion-gpt-35-turbo-16k",
"prod-chat-completion-gpt-35-turbo",
"prod-chat-completion-gpt-35-turbo-16k",
"dev-gpt-35-1106-chat-completions",
"dev-gpt-35-0125-chat-completions",
"prod-gpt-35-0125-chat-completions",
"dev-gpt-35-turbo-deucalion",
# GPT-4 models
"dev-gpt4-32k",
"dev-gpt-4-0613",
# GPT-4 Turbo models
"dev-gpt-4-turbo-chat-completions",
"dev-gpt-4-1106",
"dev-gpt-4-1106-chat-completions",
"prod-gpt-4-1106",
"prod-gpt-4-1106-chat-completions",
"dev-gpt-4-0125",
"dev-gpt-4-0125-chat-completions",
"dev-gpt-4-0125",
"prod-gpt-4-0125-chat-completions",
"prod-gpt-4-turbo-2024-04-09",
# GPT 4o models
"dev-gpt-4o-2024-05-13",
"dev-gpt-4o-2024-05-13-chat-completions",     
"prod-gpt-4o-2024-05-13",
"prod-gpt-4o-2024-05-13-chat-completions",
# GPT-4o-mini models
"dev-gpt-4o-mini-2024-07-18-chat-completions",
# GPT-4.1 LongCo model
"dev-gpt-41-longco-2025-04-14",
"gpt-41-longco-2025-04-14",
# GPT-4.5 and GPT-5 models
"dev-gpt-45-preview",
"dev-gpt-5-chat-jj",
"gpt-45-preview",
"gpt-5-chat-jj",
# GPT-5 Reasoning models
"dev-gpt-5-reasoning",
"gpt-5-reasoning-preview",
"gpt-5-reasoning",
# Anthropic Claude models
"dev-anthropic-claude-opus-4-1",
"dev-anthropic-claude-sonnet-4-5",
"dev-anthropic-claude-haiku-4-5",
"anthropic-claude-opus-4-1",
"anthropic-claude-sonnet-4-5",
"anthropic-claude-haiku-4-5",
# Phi models
"dev-phi-3-mini-128k-instruct",
"dev-phi-3-small-128k-instruct",
"dev-phi-3-medium-128k-instruct",
"dev-phi-2",
# Mistral models
"dev-mistral-7b-v01",
"dev-mistral-7b-instruct-v02",
# Mixtral models
"dev-mixtral-8x7b-instruct-v01",
# Multimodal models
"dev-gpt-4v-chat-completions",
"dev-gpt-4o-vision-2024-05-13",
# https://msasg.visualstudio.com/QAS/_wiki/wikis/QAS.wiki/176232/FHL-March-2024-Fine-tuned-and-OSS-LLMs
"dev-phi-2-chat",
"dev-mixtral-8x7b-instruct-v01-chat",
"dev-mistral-7b-instruct-v02-chat",
"dev-mistral-7b-v01-chat",
"dev-phi-3-vision-128k-instruct"
}

def get_endpoint_url(mode):
    url = ENDPOINTS.get(mode, None)
    if url is None:
        raise ValueError(f"Got {mode}, expected one of {list(ENDPOINTS.keys())}")
    return url


# Based on:
# https://eng.ms/docs/experiences-devices/m365-core/microsoft-search-assistants-intelligence-msai/substrate-intelligence/llm-api/llm-api-partner-docs/available-models/available-models.
def model_supports_chat(model_name):
    return model_name in CHAT_MODELS

def model_supports_reasoning(model_name):
    return "reasoning" in model_name.lower()

def add_oss_model_name_to_request(model_name, request):
    # needed for OSS LMs
    kw_models = ("phi-2", "mixtral", "mistral")
    if any(kw in model_name for kw in kw_models):
        if model_name.startswith("dev-"):
            model_name = model_name[4:]
        if model_name.endswith("-chat"):
            model_name = model_name[:-5]

        request["model"] = model_name
    return request


# if a model supports reasoning or chat, we prefer that endpoint
def get_preferred_endpoint(model_name):
    if model_supports_reasoning(model_name):
        return "reasoning"
    elif model_supports_chat(model_name):
        return "chat"
    return "completion"

def validate_endpoint(endpoint, model_name):
    if endpoint == "chat" and not model_supports_chat(model_name):
        raise ValueError(f"{model_name} does not support chat (check https://eng.ms/docs/experiences-devices/m365-core/microsoft-search-assistants-intelligence-msai/substrate-intelligence/llm-api/llm-api-partner-docs/available-models/available-models) or may need to update code")
    elif endpoint == "reasoning" and not model_supports_reasoning(model_name):
        raise ValueError(f"{model_name} does not support reasoning endpoint")

def _load_env_file():
    """Load key-value pairs from a local .env file into os.environ if not already set."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_env_file()


def _require_env(name):
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def _optional_env(name, default=None):
    value = os.environ.get(name)
    if value is None:
        return default
    value = value.strip()
    return value if value else default


CLIENT_ID = _require_env("SUBSTRATE_CLIENT_ID")
TENANT_ID = _require_env("SUBSTRATE_TENANT_ID")
CERT_NAME = _require_env("SUBSTRATE_CERT_NAME")
CERT_FILE = _require_env("SUBSTRATE_CERT_FILE")
VAULT_URI = _require_env("SUBSTRATE_VAULT_URI")

SCENARIO_IDS = {
    "default": _optional_env("SUBSTRATE_SCENARIO_ID_DEFAULT", None),
    "dev": _optional_env("SUBSTRATE_SCENARIO_ID_DEV", None),
}

# Cache for credential
_cached_credential = None

def get_secret_value_locally(cert_name):
    """Get certificate from Azure KeyVault using Azure CLI credentials"""
    kv_credential = AzureCliCredential()
    secret_client = SecretClient(vault_url=VAULT_URI, credential=kv_credential)
    secret = secret_client.get_secret(cert_name)
    
    if not secret.value or secret.value.strip() == "":
        raise ValueError(f"Secret {cert_name} has no value")
    
    pfx_bytes = base64.b64decode(secret.value)
    return pfx_bytes

def get_secret_value_in_pipeline(cert_file):
    """Get certificate from file (for pipeline execution)"""
    if not os.path.exists(cert_file):
        raise FileNotFoundError(f"Certificate file not found at {cert_file}")
    
    with open(cert_file, "rb") as f:
        pfx_bytes = f.read()
    return pfx_bytes

def get_or_create_credential(cert_name, cert_file, client_id):
    """
    Retrieves or creates a cached client certificate credential for authentication.
    
    This function checks if a credential is already cached and returns it if available.
    Otherwise, it loads a certificate (PFX) either from a pipeline secret or locally,
    extracts the certificate and private key, and creates a new CertificateCredential.
    """
    global _cached_credential
    
    if _cached_credential:
        return _cached_credential
    
    # Check if running inside pipeline or locally
    is_pipeline = os.environ.get("AGENT_ID") is not None
    pfx_bytes = get_secret_value_in_pipeline(cert_file) if is_pipeline else get_secret_value_locally(cert_name)
    
    # Extract certificate and private key from PFX
    private_key, certificate, additional_certs = pkcs12.load_key_and_certificates(
        pfx_bytes, 
        password=None,  # No password
        backend=default_backend()
    )
    
    if not certificate or not private_key:
        raise ValueError("Could not extract certificate or private key from PFX")
    
    # Convert to PEM format
    cert_pem = certificate.public_bytes(Encoding.PEM).decode('utf-8')
    key_pem = private_key.private_bytes(
        encoding=Encoding.PEM,
        format=PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=NoEncryption()
    ).decode('utf-8')
    
    # Combine certificate and private key
    combined_pem = cert_pem + key_pem
    
    _cached_credential = CertificateCredential(
        tenant_id=TENANT_ID,
        client_id=client_id,
        certificate_data=combined_pem.encode('utf-8'),
        send_certificate_chain=True
    )
    
    print(f"✅ Certificate credential created for client {client_id}")
    return _cached_credential


class LLMClient:
    def __init__(self, use_dev_capacity=False):
        self._use_case = "dev" if use_dev_capacity else "default"
        self._scenario_id = SCENARIO_IDS[self._use_case]
        if self._use_case == "dev" and not self._scenario_id:
            raise ValueError("Missing required environment variable for dev capacity: SUBSTRATE_SCENARIO_ID_DEV")
        # Set self._scopes based on information here:
        self._scopes = ["https://substrate.office.com/llmapi/.default"]
        
        # Certificate-based authentication
        self._credential = None
        self._cached_token = None
        self._token_expiry = None
        
        # Initialize certificate credential
        try:
            self._credential = get_or_create_credential(CERT_NAME, CERT_FILE, CLIENT_ID)
            print(f"✅ Certificate authentication initialized")
        except Exception as e:
            print(f"⚠️  Warning: Failed to initialize certificate credential: {str(e)}")
            print(f"   Make sure Azure CLI is logged in or {CERT_FILE} exists in the current directory")


    def _send_request(self, model_name, request, endpoint=None):
        if endpoint is None:
            endpoint = get_preferred_endpoint(model_name)

        validate_endpoint(endpoint, model_name)
        endpoint_url = get_endpoint_url(endpoint)

        # get the token
        token = self._get_token()

        # populate the headers
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + token,
            "X-ModelType": model_name,
        }
        if self._scenario_id is not None:
            headers["X-ScenarioGUID"] = self._scenario_id

        request = add_oss_model_name_to_request(model_name, request)
        body = str.encode(json.dumps(request))
        response = requests.post(endpoint_url, data=body, headers=headers)
        
        check_ok(response)
        check_rate_limit(response)
        return response.json()

    def send_request(self, model_name, request, endpoint=None, max_retries=3, retry_wait=60):
        """Send request with rate limit retry logic"""
        rate_limit_config = DEFAULT_RATE_LIMIT_CONFIG[self._use_case]
        wrapped = ratelimit.sleep_and_retry(ratelimit.rate_limited(calls=rate_limit_config["calls"], period=rate_limit_config["period"])(self._send_request))
        
        import time
        for retry in range(max_retries):
            try:
                return wrapped(model_name, request, endpoint=endpoint)
            except SubstrateRateLimitError as e:
                if retry < max_retries - 1:
                    print(f"⏳ Rate limited: {e}. Waiting {retry_wait} seconds before retry {retry+2}/{max_retries}...")
                    time.sleep(retry_wait)
                else:
                    print(f"❌ Rate limit exceeded after {max_retries} retries")
                    raise
            except Exception as e:
                error_str = str(e).lower()
                if 'rate' in error_str or '429' in error_str or 'limit' in error_str or 'too many' in error_str:
                    if retry < max_retries - 1:
                        print(f"⏳ Rate limit error: {e}. Waiting {retry_wait} seconds before retry {retry+2}/{max_retries}...")
                        time.sleep(retry_wait)
                    else:
                        print(f"❌ Rate limit exceeded after {max_retries} retries")
                        raise
                else:
                    raise


    def send_stream_request(self, model_name, request, endpoint=None):
        if endpoint is None:
            endpoint = get_preferred_endpoint(model_name)

        validate_endpoint(endpoint, model_name)
        endpoint_url = get_endpoint_url(endpoint)

        # get the token
        token = self._get_token()

        # populate the headers
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + token,
            "X-ModelType": model_name,
        }

        body = str.encode(json.dumps(request))
        response = requests.post(
           endpoint_url, data=body, headers=headers, stream=True
        )
        for line in response.iter_lines():
            text = line.decode("utf-8")
            if text.startswith("data: "):
                text = text[6:]
                if text == "[DONE]":
                    break
                else:
                    yield json.loads(text)

    def _get_token(self):
        """Get cached token or request new one using certificate authentication"""
        now = datetime.now()
        
        # Return cached token if still valid (with 60 second buffer)
        if self._cached_token and self._token_expiry:
            if now < self._token_expiry - timedelta(seconds=60):
                return self._cached_token
        
        # Get new token using certificate credential
        if not self._credential:
            raise ValueError(
                f"Certificate credential not initialized. Please ensure Azure CLI is logged in (az login) or {CERT_FILE} exists in the current directory."
            )
        
        try:
            token = self._credential.get_token(*self._scopes)
            self._cached_token = token.token
            self._token_expiry = datetime.fromtimestamp(token.expires_on)
            print(f"🔑 New token acquired, expires at {self._token_expiry}")
            return self._cached_token
        except Exception as e:
            raise ValueError(f"Failed to acquire token: {str(e)}")

