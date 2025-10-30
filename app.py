import streamlit as st
import pandas as pd
import boto3
import json

st.title("Patient Readmission Risk Predictor")

# Input form
age = st.number_input("Age", 30, 100)
creatinine = st.number_input("Serum Creatinine", 0.1, 10.0)
# Add other inputs...

if st.button("Predict"):
    input_df = pd.DataFrame([{
        "age": age,
        "serum_creatinine": creatinine,
        # Add other features...
    }])
    
    # Send to SageMaker Endpoint
    runtime = boto3.client('sagemaker-runtime')
    response = runtime.invoke_endpoint(
        EndpointName="rf-heart-endpoint",
        ContentType="application/json",
        Body=input_df.to_json(orient="records")
    )
    result = json.loads(response['Body'].read().decode())
    st.success(f"Predicted Risk: {result[0]}")
