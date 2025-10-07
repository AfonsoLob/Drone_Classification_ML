import json
import pickle
from typing import Any, Dict, Optional
from dataclasses import dataclass, asdict
from abc import ABC, abstractmethod
from enum import Enum


class SerializationFormat(Enum):
    """Supported serialization formats"""
    JSON = "json"
    PICKLE = "pickle"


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
    
    def serialize(self, data: Any) -> bytes:
        """Serialize data to JSON bytes"""
        try:
            json_str = json.dumps(data, default=str)
            return json_str.encode(self.encoding)
        except (TypeError, ValueError) as e:
            raise SerializationError(f"Failed to serialize to JSON: {e}")
    
    def deserialize(self, data: bytes) -> Any:
        """Deserialize JSON bytes to data"""
        try:
            json_str = data.decode(self.encoding)
            return json.loads(json_str)
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise DeserializationError(f"Failed to deserialize from JSON: {e}")


class PickleSerializer(KafkaSerializer):
    """Pickle-based serializer for Kafka messages"""
    
    def serialize(self, data: Any) -> bytes:
        """Serialize data to pickle bytes"""
        try:
            return pickle.dumps(data)
        except (pickle.PicklingError, TypeError) as e:
            raise SerializationError(f"Failed to serialize with pickle: {e}")
    
    def deserialize(self, data: bytes) -> Any:
        """Deserialize pickle bytes to data"""
        try:
            return pickle.loads(data)
        except (pickle.UnpicklingError, EOFError) as e:
            raise DeserializationError(f"Failed to deserialize from pickle: {e}")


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
            SerializationFormat.PICKLE: PickleSerializer(),
        }
        
        if format not in serializers:
            raise ValueError(f"Unsupported serialization format: {format}")
        
        return serializers[format]
    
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
    
    def deserialize_message(self, key_bytes: Optional[bytes], value_bytes: Optional[bytes]) -> KafkaMessage:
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


# Usage example
if __name__ == "__main__":
    # Create serializer with JSON format
    serializer = KafkaMessageSerializer(SerializationFormat.JSON)
    
    # Create a message
    message = KafkaMessage(
        key="user_123",
        value={
            "event": "user_login",
            "user_id": 123,
            "timestamp": 1234567890,
            "metadata": {"ip": "192.168.1.1"}
        }
    )
    
    # Serialize
    key_bytes, value_bytes = serializer.serialize_message(message)
    print(f"Serialized key: {key_bytes}")
    print(f"Serialized value: {value_bytes}")
    
    # Deserialize
    deserialized_message = serializer.deserialize_message(key_bytes, value_bytes)
    print(f"Deserialized message: {deserialized_message}")
    
    # Using pickle format
    pickle_serializer = KafkaMessageSerializer(SerializationFormat.PICKLE)
    key_bytes_pickle, value_bytes_pickle = pickle_serializer.serialize_message(message)
