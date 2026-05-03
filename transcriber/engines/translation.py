import logging
import time
from typing import Optional, List, Dict, Any, Callable
from abc import ABC, abstractmethod

from models import Segment
from config import LANGUAGES, BRIDGE_LANGUAGES

logger = logging.getLogger(__name__)

# Cache for loaded translation models
_translation_models: Dict[str, Any] = {}


class TranslationEngine(ABC):
    @abstractmethod
    def translate(self, texts: List[str], source_lang: str, target_lang: str) -> List[str]:
        pass
    
    @abstractmethod
    def is_language_pair_supported(self, source_lang: str, target_lang: str) -> bool:
        pass


class TransformersEngine(TranslationEngine):
    """Uses Helsinki-NLP/Opus-MT or NLLB-200 models via transformers."""
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.current_pair = None
    
    def _load_model(self, source_lang: str, target_lang: str):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
        import torch
        
        pair_key = f"{source_lang}-{target_lang}"
        if self.current_pair == pair_key and self.model is not None:
            return
        
        device = 0 if torch.cuda.is_available() else -1
        
        # Try NLLB-200 first (supports more language pairs)
        try:
            model_name = "facebook/nllb-200-distilled-600M"
            if pair_key not in _translation_models:
                logger.info(f"Loading NLLB-200 model for {pair_key}")
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
                _translation_models[pair_key] = (model, tokenizer)
            else:
                model, tokenizer = _translation_models[pair_key]
            
            self.model = model
            self.tokenizer = tokenizer
            self.current_pair = pair_key
            return
        except Exception as e:
            logger.warning(f"NLLB-200 load failed: {e}")
        
        # Fallback to MarianMT
        try:
            model_name = f"Helsinki-NLP/opus-mt-{source_lang}-{target_lang}"
            if pair_key not in _translation_models:
                logger.info(f"Loading MarianMT model: {model_name}")
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
                _translation_models[pair_key] = (model, tokenizer)
            else:
                model, tokenizer = _translation_models[pair_key]
            
            self.model = model
            self.tokenizer = tokenizer
            self.current_pair = pair_key
        except Exception as e:
            logger.error(f"Failed to load translation model for {pair_key}: {e}")
            raise
    
    def translate(self, texts: List[str], source_lang: str, target_lang: str) -> List[str]:
        import torch
        
        self._load_model(source_lang, target_lang)
        
        if not texts:
            return []
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self.model.to(device)
        
        results = []
        batch_size = 16
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            # For NLLB-200, set source language
            try:
                src_lang_code = self._get_nllb_lang_code(source_lang)
                tgt_lang_code = self._get_nllb_lang_code(target_lang)
                self.tokenizer.src_lang = src_lang_code
                
                inputs = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
                
                forced_bos_token_id = self.tokenizer.convert_tokens_to_ids(tgt_lang_code)
                outputs = self.model.generate(
                    **inputs,
                    forced_bos_token_id=forced_bos_token_id,
                    max_length=512,
                )
                translated = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            except Exception:
                # Fallback: simple tokenize and generate
                inputs = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
                outputs = self.model.generate(**inputs, max_length=512)
                translated = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            
            results.extend(translated)
        
        return results
    
    def _get_nllb_lang_code(self, lang: str) -> str:
        nllb_map = {
            "en": "eng_Latn", "ro": "ron_Latn", "fr": "fra_Latn",
            "de": "deu_Latn", "es": "spa_Latn", "it": "ita_Latn",
            "pt": "por_Latn", "nld": "nld_Latn", "ru": "rus_Cyrl",
            "uk": "ukr_Cyrl", "pl": "pol_Latn", "cs": "ces_Latn",
            "sk": "slk_Latn", "hu": "hun_Latn", "bg": "bul_Cyrl",
            "hr": "hrv_Latn", "sr": "srp_Cyrl", "sl": "slv_Latn",
            "el": "ell_Grek", "tr": "tur_Latn", "ar": "arb_Arab",
            "he": "heb_Hebr", "fa": "pes_Arab", "hi": "hin_Deva",
            "bn": "ben_Beng", "th": "tha_Thai", "vie": "vie_Latn",
            "id": "ind_Latn", "ms": "zsm_Latn", "ja": "jpn_Jpan",
            "ko": "kor_Hang", "zh": "zho_Hans", "sv": "swe_Latn",
            "da": "dan_Latn", "fi": "fin_Latn", "no": "nor_Latn",
            "et": "est_Latn", "lv": "lvs_Latn", "lit": "lit_Latn",
            "nl": "nld_Latn",
        }
        return nllb_map.get(lang, f"{lang}_Latn")
    
    def is_language_pair_supported(self, source_lang: str, target_lang: str) -> bool:
        return True  # NLLB-200 supports most pairs


class LLMEngine(TranslationEngine):
    """Uses a local LLM for translation with custom prompts."""
    
    GEMMA_MODELS = [
        "google/gemma-2b-it",
        "google/gemma-2b-it-q4f16_1",
        "google/gemma-7b-it",
        "google/gemma-7b-it-q4f16_1",
        "google/gemma-2-9b-it",
        "google/gemma-2-9b-it-q4f16_1",
        "google/gemma-2-27b-it",
    ]
    
    def __init__(self, model_name: str = None):
        self.model = None
        self.tokenizer = None
        self.current_model = model_name or self.GEMMA_MODELS[0]
    
    def _load_model(self):
        if self.model is not None:
            return
        
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            import torch
            
            model_name = self.current_model
            logger.info(f"Loading LLM model: {model_name}")
            
            quantization_config = None
            device = "cpu"
            
            if torch.cuda.is_available():
                device = "cuda"
                try:
                    quantization_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                    )
                except Exception as e:
                    logger.warning(f"BitsAndBytes quantization unavailable: {e}. Falling back to full precision on CPU.")
                    device = "cpu"
                    quantization_config = None
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=quantization_config,
                device_map="auto" if device == "cuda" else None,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            )
        except Exception as e:
            logger.error(f"Failed to load LLM: {e}")
            raise
    
    def translate(self, texts: List[str], source_lang: str, target_lang: str, custom_prompt: str = None) -> List[str]:
        import torch
        
        self._load_model()
        
        source_name = LANGUAGES.get(source_lang, source_lang)
        target_name = LANGUAGES.get(target_lang, target_lang)
        
        if custom_prompt:
            system_prompt = custom_prompt
        else:
            system_prompt = f"Translate the following text from {source_name} to {target_name}. Return ONLY the translation, nothing else."
        
        results = []
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        for text in texts:
            prompt = f"{system_prompt}\n\nText: {text}\n\nTranslation:"
            
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=256,
                    temperature=0.3,
                    do_sample=False,
                )
            
            decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Extract just the translation part
            if "Translation:" in decoded:
                translated = decoded.split("Translation:")[-1].strip()
            else:
                translated = decoded.replace(prompt, "").strip()
            
            results.append(translated)
        
        return results
    
    def is_language_pair_supported(self, source_lang: str, target_lang: str) -> bool:
        return True


class VLLMEngine(TranslationEngine):
    """Uses vLLM for fast LLM inference with Gemma models."""
    
    GEMMA_MODELS = LLMEngine.GEMMA_MODELS
    
    def __init__(self, model_name: str = "google/gemma-2-9b-it"):
        self.model = None
        self.sampling_params = None
        self.current_model = model_name
    
    def _load_model(self):
        if self.model is not None:
            return
        
        try:
            from vllm import LLM, SamplingParams
            import torch
            
            logger.info(f"Loading vLLM model: {self.current_model}")
            
            self.model = LLM(
                model=self.current_model,
                tensor_parallel_size=1,
                dtype="half" if torch.cuda.is_available() else "float",
            )
            self.sampling_params = SamplingParams(
                temperature=0.3,
                max_tokens=256,
            )
        except ImportError:
            logger.error("vLLM not installed. Install with: pip install vllm")
            raise
        except Exception as e:
            logger.error(f"Failed to load vLLM model: {e}")
            raise
    
    def translate(self, texts: List[str], source_lang: str, target_lang: str, custom_prompt: str = None) -> List[str]:
        self._load_model()
        
        source_name = LANGUAGES.get(source_lang, source_lang)
        target_name = LANGUAGES.get(target_lang, target_lang)
        
        if custom_prompt:
            system_prompt = custom_prompt
        else:
            system_prompt = f"Translate the following text from {source_name} to {target_name}. Return ONLY the translation, nothing else."
        
        results = []
        for text in texts:
            prompt = f"{system_prompt}\n\nText: {text}\n\nTranslation:"
            
            outputs = self.model.generate([prompt], self.sampling_params)
            translated = outputs[0].outputs[0].text.strip()
            results.append(translated)
        
        return results
    
    def is_language_pair_supported(self, source_lang: str, target_lang: str) -> bool:
        return True


class TranslationManager:
    """Manages translation engines and handles bridge translations."""
    
    def __init__(self):
        self.engines = {
            "transformers": TransformersEngine(),
            "llm": LLMEngine(),
            "vllm": VLLMEngine(),
        }
    
    def get_engine(self, engine_name: str) -> TranslationEngine:
        if engine_name not in self.engines:
            raise ValueError(f"Unknown engine: {engine_name}. Available: {list(self.engines.keys())}")
        return self.engines[engine_name]
    
    def needs_bridge(self, source_lang: str, target_lang: str) -> bool:
        """Check if a bridge translation via English is needed."""
        return (source_lang in BRIDGE_LANGUAGES and target_lang != "en") or \
               (target_lang in BRIDGE_LANGUAGES and source_lang != "en")
    
    def translate_segments(
        self,
        segments: List[Segment],
        source_lang: str,
        target_lang: str,
        engine_name: str = "transformers",
        custom_prompt: str = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> List[Segment]:
        engine = self.get_engine(engine_name)
        texts = [seg.text for seg in segments]
        
        if self.needs_bridge(source_lang, target_lang) and engine_name == "transformers":
            # Bridge translation: source -> English -> target
            if progress_callback:
                progress_callback(0.0, "Bridging: translating to English first...")
            
            if source_lang != "en":
                if cancel_check and cancel_check():
                    raise CancelledError("Translation cancelled")
                intermediate = engine.translate(texts, source_lang, "en")
            else:
                intermediate = texts
            
            if progress_callback:
                progress_callback(0.5, "Bridging: translating from English to target...")
            
            if cancel_check and cancel_check():
                raise CancelledError("Translation cancelled")
            
            translated = engine.translate(intermediate, "en", target_lang)
        else:
            if progress_callback:
                progress_callback(0.0, f"Translating with {engine_name}...")
            
            if cancel_check and cancel_check():
                raise CancelledError("Translation cancelled")
            
            kwargs = {}
            if engine_name == "llm" and custom_prompt:
                kwargs["custom_prompt"] = custom_prompt
            
            translated = engine.translate(texts, source_lang, target_lang, **kwargs)
        
        if progress_callback:
            progress_callback(1.0, "Translation complete")
        
        result_segments = []
        for i, (seg, trans) in enumerate(zip(segments, translated)):
            result_segments.append(Segment(
                id=seg.id,
                start=seg.start,
                end=seg.end,
                text=seg.text,
                translation=trans,
            ))
        
        return result_segments
    
    def get_supported_languages(self) -> Dict[str, str]:
        return LANGUAGES


class CancelledError(Exception):
    pass

# Singleton
translation_manager = TranslationManager()
