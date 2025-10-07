from datetime import datetime, timezone
from sigmf import SigMFFile

class SPAR:
    VERSION = '0.3.0'
    ANN_STATE_KEY = 'spar:annotation_state'
    ANN_LEVEL_KEY = 'spar:annotation_level'
    ALGORITHMS_KEY = 'spar:algorithms'
    SNR_KEY = 'spar:snr'
    NOISE_LEVEL_KEY = 'spar:noise_level'
    DET_SCORE_KEY = 'spar:det_score'
    CLS_SCORE_KEY = 'spar:cls_score'
    OOD_SCORE_KEY = 'spar:ood_score'
    RESULTS_KEY = 'spar:results'

    @staticmethod
    def current_datetime(fractional_seconds: bool=False) -> str:
        dt = datetime.now(timezone.utc)
        #dt.astimezone(timezone.utc)
        if fractional_seconds:
            return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        else:
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    
    @staticmethod
    def get_algorithm_object(name: str, related_fields: list, datetime: str=None,
            version: str=None, params: dict=None, comment: str=None) -> dict:
        if datetime is None: datetime = SPAR.current_datetime()
        alg = {"name": name, "datetime": datetime, "related_fields": related_fields}
        if version is not None: alg["version"] = version
        if params is not None: alg["params"] = params
        if comment is not None: alg["comment"] = comment
        return alg

    @staticmethod
    def get_results_key(algorithm: dict) -> str:
        name, datetime = algorithm["name"], algorithm["datetime"]
        return f"{name}_{datetime}"

    @staticmethod
    def add_algorithm_object(sig: SigMFFile, algorithm: dict):
        algs = sig.get_global_field(SPAR.ALGORITHMS_KEY, [])
        algs.append(algorithm)
        sig.set_global_field(SPAR.ALGORITHMS_KEY, algs)

    @staticmethod
    def add_extension(sig: SigMFFile):
        ext = {"name": "spar", "version": SPAR.VERSION, "optional": True}
        extensions = sig.get_global_field(SigMFFile.EXTENSIONS_KEY, [])
        extensions = [ex for ex in extensions if ex["name"] != "spar"]
        extensions.append(ext)
        sig.set_global_field(SigMFFile.EXTENSIONS_KEY, extensions)
