"""Safe translation boundary. Configure a provider before enabling translation."""
import os
def translate_text(text,target_language,source_language="auto"):
    provider=os.getenv("NEWSBOT_TRANSLATION_PROVIDER","none").lower()
    if provider in {"","none"}: return {"translated_text":None,"status":"not_configured","message":"Translation provider is not configured. Original text is unchanged."}
    return {"translated_text":None,"status":"unsupported_provider","message":f"Provider '{provider}' needs an implementation and credentials before use."}
