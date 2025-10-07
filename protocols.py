import json
import base64
from typing import Any, Dict, Optional
from dataclasses import dataclass, asdict
from abc import ABC, abstractmethod
from enum import Enum


class SerializationFormat(Enum):
    """Supported serialization formats"""
    JSON = "json"
    PICKLE = "pickle"
    AVRO = "avro"


class KafkaSerializer(ABC):
    """Abstract base class for Kafka serializers"""
    
    @abstractmethod
    def serialize(self, data: Any) -> bytes:
        """Serialize data to bytes"""
        pass
    
    @abstractmethod
    def deserialize(self, data: bytes) -> Any:
        """Deserialize bytes to data"""
        pass


class JSONSerializer(KafkaSerializer):
    """JSON-based serializer for Kafka messages"""
    
    def __init__(self, encoding: str = 'utf-8'):
        self.encoding = encoding
    
    def prepare_for_json(self, obj: Any) -> Any:
        """Recursively prepare object for JSON serialization (now public)"""
        if isinstance(obj, bytes):
            # Encode bytes as base64 string
            return base64.b64encode(obj).decode('ascii')
        elif isinstance(obj, dict):
            return {k: self.prepare_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self.prepare_for_json(item) for item in obj]
        else:
            return obj
    
    def restore_from_json(self, obj: Any) -> Any:
        """Recursively restore object from JSON deserialization"""
        if isinstance(obj, dict):
            return {k: self.restore_from_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self.restore_from_json(item) for item in obj]
        else:
            return obj
    
    def serialize(self, data: Any) -> bytes:
        """Serialize data to JSON bytes"""
        try:
            prepared_data = self.prepare_for_json(data)
            json_str = json.dumps(prepared_data, default=str)
            return json_str.encode(self.encoding)
        except (TypeError, ValueError) as e:
            raise SerializationError(f"Failed to serialize to JSON: {e}")
    
    def deserialize(self, data: bytes) -> Any:
        """Deserialize JSON bytes to data"""
        try:
            json_str = data.decode(self.encoding)
            parsed_data = json.loads(json_str)
            return self.restore_from_json(parsed_data)
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise DeserializationError(f"Failed to deserialize from JSON: {e}")


@dataclass
class KafkaMessage:
    """Data class representing a Kafka message"""
    key: Optional[str] = None
    value: Optional[Dict[str, Any]] = None
    headers: Optional[Dict[str, str]] = None
    timestamp: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert message to dictionary"""
        return asdict(self)


class KafkaMessageSerializer:
    """Main serializer class for Kafka messages with multiple format support"""
    
    def __init__(self, format: SerializationFormat = SerializationFormat.JSON):
        self.format = format
        self.serializer = self._get_serializer(format)
    
    def _get_serializer(self, format: SerializationFormat) -> KafkaSerializer:
        """Get the appropriate serializer based on format"""
        serializers = {
            SerializationFormat.JSON: JSONSerializer(),
        }
        
        if format not in serializers:
            raise ValueError(f"Unsupported serialization format: {format}")
        
        return serializers[format]
    
    def encode_bytes(self, data: bytes) -> str:
        """Encode bytes to base64 string for transport"""
        return base64.b64encode(data).decode('ascii')
    
    def decode_bytes(self, encoded: str) -> bytes:
        """Decode base64 string back to bytes"""
        return base64.b64decode(encoded)
    
    def serialize_key(self, key: Any) -> Optional[bytes]:
        """Serialize message key to bytes"""
        if key is None:
            return None
        return self.serializer.serialize(key)
    
    def serialize_value(self, value: Any) -> Optional[bytes]:
        """Serialize message value to bytes"""
        if value is None:
            return None
        return self.serializer.serialize(value)
    
    def serialize_message(self, message: KafkaMessage) -> tuple[Optional[bytes], Optional[bytes]]:
        """Serialize complete Kafka message (key, value)"""
        key_bytes = self.serialize_key(message.key)
        value_bytes = self.serialize_value(message.value)
        return key_bytes, value_bytes
    
    def deserialize_key(self, key_bytes: Optional[bytes]) -> Any:
        """Deserialize message key from bytes"""
        if key_bytes is None:
            return None
        return self.serializer.deserialize(key_bytes)
    
    def deserialize_value(self, value_bytes: Optional[bytes]) -> Any:
        """Deserialize message value from bytes"""
        if value_bytes is None:
            return None
        return self.serializer.deserialize(value_bytes)
    
    def deserialize_message(self, key_bytes: Optional[bytes], 
                          value_bytes: Optional[bytes]) -> KafkaMessage:
        """Deserialize complete Kafka message from bytes"""
        key = self.deserialize_key(key_bytes)
        value = self.deserialize_value(value_bytes)
        return KafkaMessage(key=key, value=value)


class SerializationError(Exception):
    """Exception raised when serialization fails"""
    pass


class DeserializationError(Exception):
    """Exception raised when deserialization fails"""
    pass