from pydantic import BaseModel

class FileTypeMap(BaseModel):
    file_types: dict[str, str] = {
        "syllabus": "syllabus",
        "lecture": "lecture",
        "overview": "overview"
    }

    def is_valid_type(self, file_type: str) -> bool:
        return self.file_types.get(file_type) is not None
    
    def get_types(self) -> list[str]:
        return list(self.file_types.keys())
    
    def get_topics(self) -> list[str]:
        return list(self.file_types.values())