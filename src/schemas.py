from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DocumentType(str, Enum):
    PASSPORT_TD3 = "passport_td3"
    ID_CARD_TD1 = "id_card_td1"
    ID_CARD_TD2 = "id_card_td2"
    UNKNOWN = "unknown"


class MRZData(BaseModel):
    format: str = Field(default="UNKNOWN", description="ICAO 9303 MRZ format: TD1, TD2, TD3, or UNKNOWN")
    raw_lines: list[str] = Field(default_factory=list)
    document_code: Optional[str] = None
    issuing_country: Optional[str] = None
    surname: Optional[str] = None
    given_names: Optional[str] = None
    document_number: Optional[str] = None
    nationality: Optional[str] = None
    date_of_birth: Optional[str] = Field(default=None, description="ISO 8601 YYYY-MM-DD")
    sex: Optional[str] = None
    expiry_date: Optional[str] = Field(default=None, description="ISO 8601 YYYY-MM-DD")
    optional_data: Optional[str] = None
    checksums_valid: bool = False
    checksum_details: dict[str, bool] = Field(default_factory=dict)
    corrections: list[str] = Field(default_factory=list)


class ExtractedFields(BaseModel):
    full_name: Optional[str] = Field(default=None, description="ФИО (Full name)")
    surname: Optional[str] = Field(default=None, description="Фамилия")
    given_names: Optional[str] = Field(default=None, description="Имя / Имена")
    patronymic: Optional[str] = Field(default=None, description="Отчество (при наличии)")
    nationality: Optional[str] = Field(default=None, description="Гражданство (3-буквенный код ICAO)")
    date_of_birth: Optional[str] = Field(default=None, description="Дата рождения (YYYY-MM-DD)")
    document_series: Optional[str] = Field(default=None, description="Серия паспорта (если выделяется)")
    document_number: Optional[str] = Field(default=None, description="Номер паспорта / удостоверения")
    full_document_number: Optional[str] = Field(default=None, description="Полный номер документа")
    mrz_raw: Optional[str] = Field(default=None, description="Сырая машиночитаемая зона (строки через \\n)")


class ValidationReport(BaseModel):
    is_valid: bool = False
    used_llm: bool = False
    llm_model: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)
    corrections: list[str] = Field(default_factory=list)


class PassportParseResult(BaseModel):
    source_file: str
    document_type: DocumentType = DocumentType.UNKNOWN
    fields: ExtractedFields = Field(default_factory=ExtractedFields)
    mrz: Optional[MRZData] = None
    ocr_text_lines: list[str] = Field(default_factory=list)
    validation: ValidationReport = Field(default_factory=ValidationReport)
