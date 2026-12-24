
from src.common.risk import Risk, RiskLevel


def main():

    print("\n===== RISK MODEL TEST =====")

    # 1. Create low-risk assessment
    risk = Risk(
        track_id=1,
        risk_score=20.0,
        risk_level=RiskLevel.LOW,
    )

    assert risk.track_id == 1
    assert risk.risk_level == RiskLevel.LOW
    assert not risk.is_high_risk

    print("1. Risk creation: PASSED")

    # 2. Validate risk score
    assert 0.0 <= risk.risk_score <= 100.0

    print("2. Risk score validation: PASSED")

    # 3. Add risk reason
    risk.add_reason("Person entered a restricted zone")

    assert len(risk.reasons) == 1

    print("3. Risk reason addition: PASSED")

    # 4. Test high-risk assessment
    high_risk = Risk(
        track_id=2,
        risk_score=85.0,
        risk_level=RiskLevel.HIGH,
    )

    assert high_risk.is_high_risk

    print("4. High-risk identification: PASSED")

    # 5. Test critical-risk assessment
    critical_risk = Risk(
        track_id=3,
        risk_score=95.0,
        risk_level=RiskLevel.CRITICAL,
    )

    assert critical_risk.is_high_risk

    print("5. Critical-risk identification: PASSED")

    # 6. Test multiple reasons
    critical_risk.add_reason("Suspicious behavior detected")
    critical_risk.add_reason("Repeated restricted-zone entry")

    assert len(critical_risk.reasons) == 2

    print("6. Multiple risk reasons: PASSED")

    print("\nAll Risk model tests passed!")


if __name__ == "__main__":
    main()
