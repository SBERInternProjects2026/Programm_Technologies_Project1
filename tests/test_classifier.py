import pytest

from triage_service.classifier import MODEL, NaiveBayesTriage, tokenize
from triage_service.privacy import redact


@pytest.mark.parametrize("text,expected", [
    ("Нужна история авто по VIN и пробег", "vehicle_data"),
    ("Проверить машину и ДТП по номеру кузова", "vehicle_data"),
    ("Получить сведения о контрагенте по ИНН", "company_check"),
    ("Проверить регистрацию юридического лица", "company_check"),
    ("Получаю ошибку авторизации API при HTTP запросе", "api_integration"),
    ("Как отправить JSON в endpoint интеграции", "api_integration"),
    ("Где оплатить счет за подписку?", "billing"),
    ("Не могу скачать чек за платеж", "billing"),
    ("Привет, хочется поговорить о погоде", "other"),
])
def test_known_examples(text, expected):
    assert MODEL.classify(text).category == expected


def test_confidence_range():
    result = MODEL.classify("Нужен счет для оплаты подписки")
    assert 0 <= result.confidence <= 1
    assert isinstance(result.matches, tuple)


def test_unknown_query_goes_to_manual_review():
    result = MODEL.classify("zqxw ytttt xxxzz")
    assert result.requires_review
    assert result.category == "other"
    assert result.confidence == 0


def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        MODEL.classify("   ")


def test_malformed_training_set_rejected():
    with pytest.raises(ValueError):
        NaiveBayesTriage({"only_one": ("text",)})
    with pytest.raises(ValueError):
        NaiveBayesTriage({"a": ("abc",), "b": ()})
    with pytest.raises(ValueError):
        NaiveBayesTriage(alpha=0)


def test_case_insensitive_tokenizer():
    assert tokenize("VIN vin АвТо") == ["vin", "vin", "авто"]


def test_redacts_email():
    assert "[REDACTED_EMAIL]" in redact("Напишите на user@example.com")


def test_redacts_russian_phone():
    for number in ["+7 (999) 111-22-33", "8 999 111 22 33"]:
        assert "[REDACTED_PHONE]" in redact(f"Мой номер {number}")


def test_redacts_bearer_token():
    assert "secret-long-token-value" not in redact("Bearer secret-long-token-value")


def test_redacts_api_key():
    secret = "sk-" + "x" * 32
    assert secret not in redact(secret)


def test_preserves_non_sensitive_text():
    assert redact("Нужна история автомобиля") == "Нужна история автомобиля"
