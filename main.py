import torch
import logging
import os
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s',
    filename='pipeline.log',
    filemode='w'
)


class AgentState(TypedDict):
    """
    Represents the state of our classification pipeline.
    """
    input_text: str
    prediction: Optional[int]
    confidence: Optional[float]
    llm_suggestion: Optional[str] # New field for the LLM's opinion
    final_label: Optional[str]
    fallback_invoked: bool


if not os.getenv("GOOGLE_API_KEY"):
    print("ERROR: GOOGLE_API_KEY environment variable not set.")
    exit()

def load_sentiment_model(model_path: str):
    """Loads a fine-tuned transformer model and tokenizer."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        logging.info(f"Successfully loaded model from {model_path}")
        return tokenizer, model
    except OSError:
        logging.error(f"Could not find model at path: {model_path}. Please ensure path is correct.")
        print(f"ERROR: Could not find model at path: {model_path}. Exiting.")
        exit()

TOKENIZER, MODEL = load_sentiment_model("./fine_tuned_model")
LLM = ChatGoogleGenerativeAI(model="gemini-2.0-flash-lite", temperature=0) # Initialize the LLM
CONFIDENCE_THRESHOLD = 0.80
ID_TO_LABEL = {0: "Negative", 1: "Positive"}


def inference_node(state: AgentState) -> AgentState:
    """Runs classification using the local fine-tuned model."""
    logging.info("--- Entering Inference Node ---")
    input_text = state['input_text']
    inputs = TOKENIZER(input_text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = MODEL(**inputs)
        probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
        confidence, prediction = torch.max(probabilities, dim=-1)
    pred_item, conf_item = prediction.item(), confidence.item()
    logging.info(f"Initial prediction: '{ID_TO_LABEL[pred_item]}' with confidence: {conf_item:.2%}")
    return {**state, "prediction": pred_item, "confidence": conf_item}

def zero_shot_llm_node(state: AgentState) -> AgentState:
    """Gets a second opinion from a general-purpose LLM."""
    logging.info("--- Entering Zero-Shot LLM Node ---")
    input_text = state['input_text']
    prompt = f"""Analyze the sentiment of the following text. Your response must be only one word: either "Positive" or "Negative".

Text: "{input_text}"
"""
    print("\nGetting a second opinion from an LLM...")
    try:
        response = LLM.invoke(prompt)
        # Basic parsing to ensure clean output
        llm_suggestion = "Positive" if "positive" in response.content.lower() else "Negative"
        logging.info(f"LLM suggested: {llm_suggestion}")
        return {**state, "llm_suggestion": llm_suggestion}
    except Exception as e:
        logging.error(f"LLM invocation failed: {e}")
        return {**state, "llm_suggestion": "Error"}

def user_choice_node(state: AgentState) -> AgentState:
    """Presents both suggestions to the user for a final decision."""
    logging.info("--- Entering User Choice Node ---")
    original_model_pred = ID_TO_LABEL.get(state['prediction'])
    confidence = state['confidence']
    llm_suggestion = state['llm_suggestion']

    print("\n--- Please Make the Final Choice ---")
    print(f"Your Text: '{state['input_text']}'")
    print(f"1. Our fine-tuned model suggested: '{original_model_pred}' (Confidence: {confidence:.2%})")
    print(f"2. A general LLM suggested: '{llm_suggestion}'")

    while True:
        choice = input("Enter your choice (1, 2, or type 'p'/'n' to override): ").strip().lower()
        if choice == '1':
            final_label = original_model_pred
            break
        elif choice == '2':
            final_label = llm_suggestion
            break
        elif choice == 'p':
            final_label = "Positive"
            break
        elif choice == 'n':
            final_label = "Negative"
            break
        else:
            print("Invalid input. Please try again.")

    logging.info(f"User chose '{final_label}' as the final label.")
    return {**state, "final_label": final_label, "fallback_invoked": True}

def accept_prediction_node(state: AgentState) -> AgentState:
    """Finalizes the state when the model's prediction is accepted."""
    logging.info("--- Entering Accept Prediction Node ---")
    predicted_label = ID_TO_LABEL[state['prediction']]
    return {**state, "final_label": predicted_label, "fallback_invoked": False}


def confidence_check(state: AgentState) -> str:
    """Evaluates confidence and directs the graph's flow."""
    logging.info("--- Performing Confidence Check ---")
    if state.get('confidence', 0.0) >= CONFIDENCE_THRESHOLD:
        logging.info(f"Confidence is high. Accepting prediction.")
        return "accept"
    else:
        logging.info(f"Confidence is low. Triggering fallback with LLM.")
        return "fallback"


# Build the Graph 
workflow = StateGraph(AgentState)
workflow.add_node("InferenceNode", inference_node)
workflow.add_node("ZeroShotLLMNode", zero_shot_llm_node) # Add new node
workflow.add_node("UserChoiceNode", user_choice_node)   
workflow.add_node("AcceptPredictionNode", accept_prediction_node)

workflow.set_entry_point("InferenceNode")

workflow.add_conditional_edges(
    "InferenceNode",
    confidence_check,
    {
        "accept": "AcceptPredictionNode",
        "fallback": "ZeroShotLLMNode" # Route fallback to the LLM node first
    }
)


workflow.add_edge("ZeroShotLLMNode", "UserChoiceNode")
workflow.add_edge("UserChoiceNode", END)
workflow.add_edge("AcceptPredictionNode", END)

app = workflow.compile()

try:
    graph_svg = app.get_graph().draw_mermaid()
    with open("self_healing_pipeline.mmd", "w") as f:
        f.write(graph_svg)
    print("\nGraph visualization saved to 'self_healing_pipeline.mmd'")
except Exception as e:
    print(f"Could not generate graph visualization: {e}")
    
if __name__ == "__main__":
    print("\n--- Self-Healing Classification Pipeline (with LLM Second Opinion) ---")
    print(f"Confidence Threshold is set to {CONFIDENCE_THRESHOLD:.0%}")
    print("Logs are being saved to 'pipeline.log'")
    print("Type 'exit' to quit.")

    while True:
        user_input = input("\nEnter text to classify: ")
        if user_input.lower() == 'exit':
            break

        initial_state = {"input_text": user_input}
        final_state = app.invoke(initial_state)
        
        print("\n--- Final Result ---")
        print(f"Original Text: '{final_state['input_text']}'")
        print(f"Final Label: {final_state['final_label']}")
        if final_state['fallback_invoked']:
            print("Correction source: User Choice (with LLM assist)")
        else:
            print(f"Correction source: Model (Confidence: {final_state['confidence']:.2%})")
        print("--------------------")