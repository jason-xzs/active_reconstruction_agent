"""Select saved ChatGPT CLI authentication or the explicit legacy API route."""
from contextlib import nullcontext
import os
from policy.agent_gateway import AgentConfig


def authentication_mode():
    mode=os.getenv('HARNESS_AUTH_MODE','chatgpt')
    if mode not in ('chatgpt','api-key'):raise ValueError('Choose chatgpt or api-key harness authentication')
    return mode


def harness_config(mode,role='action'):
    if mode=='api-key':return AgentConfig.from_env(role)
    # Do not read apikey.txt or obtain/forward account OAuth credentials. Codex
    # itself owns saved login credentials, refresh and subscription routing.
    prefix='AGENT_'+role.upper() if role else 'AGENT'
    return AgentConfig(model=os.getenv(prefix+'_MODEL',os.getenv('AGENT_MODEL','gpt-6-sol')),
        reasoning_effort=os.getenv(prefix+'_REASONING_EFFORT',os.getenv('AGENT_REASONING_EFFORT','medium')))


class AccountSessionState:
    """Tool handoff state only: no proxy, external requests or API credential."""
    requests=None
    max_requests=max_tokens=None
    budget_stop_reason=upstream_http_status=upstream_error_code=retry_after_seconds=None
    handoff=False
    def local_tool(self):return nullcontext()
    def close(self):pass


def provider_settings(mode,proxy):
    if mode=='chatgpt':return {'model_provider':'openai','forced_login_method':'chatgpt'}
    return {'model_provider':'active_reconstruction','model_providers.active_reconstruction.name':'Harness measured provider',
        'model_providers.active_reconstruction.base_url':proxy.url,
        'model_providers.active_reconstruction.env_key':'HARNESS_LOCAL_AUTH',
        'model_providers.active_reconstruction.wire_api':'responses',
        'model_providers.active_reconstruction.supports_websockets':False,
        'model_providers.active_reconstruction.request_max_retries':0,
        'model_providers.active_reconstruction.stream_max_retries':0,
        'model_providers.active_reconstruction.stream_idle_timeout_ms':1200000}


def authentication_manifest(mode,credential_file,environment):
    if mode=='chatgpt':return {'kind':'chatgpt','credential_owner':'Codex CLI saved login',
        'API_key_used':False,'custom_proxy_used':False,'interactive_account_auth_modified':False,
        'usage_scope':'CLI aggregate when available; provider request count and interrupted usage unknown'}
    return {'kind':'api_key','credential_file':str(credential_file),
        'provider_base_url':environment['GPT6_ASTRA_BASE_URL'],'interactive_account_auth_modified':False}


def cli_environment(mode):
    env={k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ('KEY','TOKEN','SECRET','AUTH'))}
    # This CLI is an experiment owned by the harness, not a nested IDE turn.
    # Keep CODEX_HOME for saved account credentials; select its task thread only
    # through the explicit `exec resume` argument recorded by the harness.
    for key in ('CODEX_INTERNAL_ORIGINATOR_OVERRIDE','CODEX_THREAD_ID','CODEX_SESSION_ID','CODEX_TOOL_CALL_ID'):
        env.pop(key,None)
    if mode=='chatgpt':
        env={k:v for k,v in env.items() if not k.startswith('GPT6_ASTRA') and k!='OPENAI_BASE_URL'}
    else:env['HARNESS_LOCAL_AUTH']='loopback-only'
    env['NO_PROXY']='127.0.0.1,localhost,::1';env['no_proxy']=env['NO_PROXY']
    return env
