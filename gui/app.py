"""Gradio web interface communicating with the Bank Marketing FastAPI backend."""

import os
from typing import Any

import gradio as gr
import httpx

from mylib.schema import CATEGORIES, ClientFeatures

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")


def _default(field_name: str) -> Any:
    return ClientFeatures.model_fields[field_name].examples[0]


def _build_payload(
    age: float | int | None,
    job: str,
    marital: str,
    education: str,
    default: str,
    housing: str,
    loan: str,
    contact: str,
    campaign: float | int | None,
    pdays: float | int | None,
    previous: float | int | None,
    poutcome: str,
    emp_var_rate: float | None,
    cons_price_idx: float | None,
    cons_conf_idx: float | None,
    euribor3m: float | None,
    nr_employed: float | None,
) -> dict[str, Any]:
    numeric_values = (
        age,
        campaign,
        pdays,
        previous,
        emp_var_rate,
        cons_price_idx,
        cons_conf_idx,
        euribor3m,
        nr_employed,
    )
    if any(value is None for value in numeric_values):
        raise gr.Error("Please fill in all numeric fields before predicting.")

    return {
        "age": int(age),
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "campaign": int(campaign),
        "pdays": int(pdays),
        "previous": int(previous),
        "poutcome": poutcome,
        "emp_var_rate": float(emp_var_rate),
        "cons_price_idx": float(cons_price_idx),
        "cons_conf_idx": float(cons_conf_idx),
        "euribor3m": float(euribor3m),
        "nr_employed": float(nr_employed),
    }


def predict_deposit(
    age: float | int | None,
    job: str,
    marital: str,
    education: str,
    default: str,
    housing: str,
    loan: str,
    contact: str,
    campaign: float | int | None,
    pdays: float | int | None,
    previous: float | int | None,
    poutcome: str,
    emp_var_rate: float | None,
    cons_price_idx: float | None,
    cons_conf_idx: float | None,
    euribor3m: float | None,
    nr_employed: float | None,
) -> tuple[str, float, float, dict[str, Any]]:
    """Send client features to POST /predict and return formatted outputs."""
    payload = _build_payload(
        age,
        job,
        marital,
        education,
        default,
        housing,
        loan,
        contact,
        campaign,
        pdays,
        previous,
        poutcome,
        emp_var_rate,
        cons_price_idx,
        cons_conf_idx,
        euribor3m,
        nr_employed,
    )

    try:
        response = httpx.post(f"{API_URL}/predict", json=payload, timeout=30.0)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text
        try:
            detail = str(exc.response.json().get("detail", detail))
        except ValueError:
            pass
        raise gr.Error(f"API error ({exc.response.status_code}): {detail}") from exc
    except httpx.RequestError as exc:
        raise gr.Error(f"Could not reach API at {API_URL}: {exc}") from exc

    data = response.json()
    decision = f"{data['label'].upper()} (prediction={data['prediction']})"
    return decision, float(data["probability"]), float(data["threshold"]), data


def build_demo() -> gr.Blocks:
    """Construct the Gradio Blocks application."""
    with gr.Blocks(title="Bank Marketing Term Deposit Predictor") as demo:
        gr.Markdown("# Bank Marketing — Term Deposit Prediction")
        gr.Markdown(f"Connected backend: `{API_URL}`")

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Client features")
                age_in = gr.Number(
                    value=_default("age"),
                    label="Age",
                    precision=0,
                    minimum=17,
                    maximum=100,
                )
                job_in = gr.Dropdown(
                    choices=CATEGORIES["job"],
                    value=_default("job"),
                    label="Job",
                )
                marital_in = gr.Dropdown(
                    choices=CATEGORIES["marital"],
                    value=_default("marital"),
                    label="Marital status",
                )
                education_in = gr.Dropdown(
                    choices=CATEGORIES["education"],
                    value=_default("education"),
                    label="Education",
                )
                default_in = gr.Dropdown(
                    choices=CATEGORIES["default"],
                    value=_default("default"),
                    label="Credit in default",
                )
                housing_in = gr.Dropdown(
                    choices=CATEGORIES["housing"],
                    value=_default("housing"),
                    label="Housing loan",
                )
                loan_in = gr.Dropdown(
                    choices=CATEGORIES["loan"],
                    value=_default("loan"),
                    label="Personal loan",
                )

            with gr.Column():
                gr.Markdown("### Campaign features")
                contact_in = gr.Dropdown(
                    choices=CATEGORIES["contact"],
                    value=_default("contact"),
                    label="Contact channel",
                )
                campaign_in = gr.Number(
                    value=_default("campaign"),
                    label="Contacts in this campaign",
                    precision=0,
                    minimum=1,
                )
                pdays_in = gr.Number(
                    value=_default("pdays"),
                    label="Days since previous contact (999 = never)",
                    precision=0,
                    minimum=0,
                )
                previous_in = gr.Number(
                    value=_default("previous"),
                    label="Previous contacts",
                    precision=0,
                    minimum=0,
                )
                poutcome_in = gr.Dropdown(
                    choices=CATEGORIES["poutcome"],
                    value=_default("poutcome"),
                    label="Outcome of previous campaign",
                )

                with gr.Accordion("Macroeconomic indicators", open=False):
                    emp_var_rate_in = gr.Number(
                        value=_default("emp_var_rate"),
                        label="Employment variation rate (emp_var_rate)",
                    )
                    cons_price_idx_in = gr.Number(
                        value=_default("cons_price_idx"),
                        label="Consumer price index (cons_price_idx)",
                    )
                    cons_conf_idx_in = gr.Number(
                        value=_default("cons_conf_idx"),
                        label="Consumer confidence index (cons_conf_idx)",
                    )
                    euribor3m_in = gr.Number(
                        value=_default("euribor3m"),
                        label="Euribor 3-month rate (euribor3m)",
                    )
                    nr_employed_in = gr.Number(
                        value=_default("nr_employed"),
                        label="Number of employees (nr_employed)",
                    )

        predict_btn = gr.Button("Predict", variant="primary")

        with gr.Row():
            decision_out = gr.Textbox(label="Decision", interactive=False)
            prob_out = gr.Number(label="Calibrated Probability", interactive=False)
            threshold_out = gr.Number(label="Decision Threshold", interactive=False)

        raw_out = gr.JSON(label="Raw API Response")

        predict_btn.click(
            fn=predict_deposit,
            inputs=[
                age_in,
                job_in,
                marital_in,
                education_in,
                default_in,
                housing_in,
                loan_in,
                contact_in,
                campaign_in,
                pdays_in,
                previous_in,
                poutcome_in,
                emp_var_rate_in,
                cons_price_idx_in,
                cons_conf_idx_in,
                euribor3m_in,
                nr_employed_in,
            ],
            outputs=[decision_out, prob_out, threshold_out, raw_out],
        )

    return demo


if __name__ == "__main__":  # pragma: no cover
    demo_app = build_demo()
    demo_app.launch(server_name="0.0.0.0", server_port=7860)
