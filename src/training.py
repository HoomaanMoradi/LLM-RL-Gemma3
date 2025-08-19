"""Reinforcement Learning training module for LLM fine-tuning.

This module implements Proximal Policy Optimization (PPO) for fine-tuning
large language models using reinforcement learning.
"""

import os
import time
import logging
from typing import Dict, List, Tuple, Optional, Union, Any
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from datasets import load_from_disk
from openai import OpenAI
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# Local imports
from .data_ingestion import DataIngestion
from .logger import get_logger


class PPOTrainer:
    """Main class for PPO-based LLM fine-tuning."""
    
    def _generate_with_qwen(self, messages: List[Dict[str, str]], temperature: float = None,
                          top_p: float = None, max_tokens: int = None,
                          thinking: bool = None, reasoning: bool = None) -> str:
        """Generate text using Qwen model via NVIDIA API.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            temperature: Controls randomness (0.0 to 1.0) - uses config default if None
            top_p: Nucleus sampling parameter - uses config default if None
            max_tokens: Maximum number of tokens to generate - uses config default if None
            thinking: Whether to enable thinking mode - uses config default if None
            reasoning: Whether to enable reasoning mode - uses config default if None

        Returns:
            Generated text as a string
        """
        # Get configuration values with defaults
        api_config = self.config.get("api", {})
        qwen_config = api_config.get("qwen_generation", {})

        # Use provided values or fall back to config defaults
        temperature = temperature if temperature is not None else qwen_config.get("temperature", 0.2)
        top_p = top_p if top_p is not None else qwen_config.get("top_p", 0.7)
        max_tokens = max_tokens if max_tokens is not None else qwen_config.get("max_tokens", 8192)
        thinking = thinking if thinking is not None else qwen_config.get("thinking", False)
        reasoning = reasoning if reasoning is not None else qwen_config.get("reasoning", False)

        # Get API credentials from config
        api_key = api_config.get("openai_api_key")
        base_url = api_config.get("base_url", "https://integrate.api.nvidia.com/v1")

        client = OpenAI(
            base_url=base_url,
            api_key=api_key
        )

        completion = client.chat.completions.create(
            model=self.config["models"]["reward_model"],
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            extra_body={"chat_template_kwargs": {"thinking": thinking, "reasoning": reasoning}},
            stream=False
        )

        return completion.choices[0].message.content
    
    def _generate_with_gemma(self, messages: List[Dict[str, str]], max_new_tokens: int = None) -> str:
        """Generate text using Gemma model.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            max_new_tokens: Maximum number of new tokens to generate - uses config default if None

        Returns:
            Generated text as a string
        """
        from transformers import AutoTokenizer, AutoModelForCausalLM

        # Get configuration values
        gemma_config = self.config.get("llm", {}).get("gemma_generation", {})
        max_new_tokens = max_new_tokens if max_new_tokens is not None else gemma_config.get("max_new_tokens", 400)

        # Load model and tokenizer using config
        model_name = self.config["models"]["policy_model"]
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        
        # Apply chat template
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        
        # Generate output
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
        
        # Decode and return the generated text
        return tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:])
    
    def __init__(self, config_path: Union[str, dict, Path] = None):
        """Initialize the PPO trainer.
        
        Args:
            config_path: Either a path to the configuration YAML file or a configuration dictionary.
        """
        self.logger = get_logger(__name__)
        
        if config_path is None:
            config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config', 'config.yaml')
            
        if isinstance(config_path, dict):
            self.config = config_path
        else:
            self.config = self._load_config(config_path)
            
        self.qwen_api_call_count = 0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Configure debug mode based on config
        debug_mode = self.config.get("logging", {}).get("debug_mode", False)
        if debug_mode:
            self.logger.setLevel(logging.DEBUG)
            # Also set file handler to DEBUG level
            for handler in logging.getLogger().handlers:
                if isinstance(handler, logging.FileHandler):
                    handler.setLevel(logging.DEBUG)

        # Suppress transformers warnings
        logging.getLogger("transformers.generation.utils").setLevel(logging.ERROR)
        
    def _load_config(self, config_path: Union[str, Path, dict]) -> dict:
        """Load configuration from YAML file or use provided config dictionary.
        
        Args:
            config_path: Either a path to the configuration YAML file or a configuration dictionary.
            
        Returns:
            dict: The loaded or provided configuration.
            
        Raises:
            FileNotFoundError: If the config file doesn't exist and config_path is a string/Path.
            yaml.YAMLError: If there's an error parsing the YAML file.
            TypeError: If config_path is neither a string/Path nor a dictionary.
        """
        if isinstance(config_path, dict):
            self.logger.info("Using provided configuration dictionary")
            return config_path
            
        if not isinstance(config_path, (str, Path)):
            raise TypeError(f"Expected str, Path, or dict for config_path, got {type(config_path).__name__}")
            
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            self.logger.info(f"Loaded configuration from {config_path}")
            return config
        except FileNotFoundError as e:
            self.logger.error(f"Configuration file not found: {config_path}")
            raise FileNotFoundError(f"Configuration file not found: {config_path}") from e
        except yaml.YAMLError as e:
            self.logger.error(f"Error parsing YAML configuration: {e}")
            raise yaml.YAMLError(f"Error parsing YAML configuration: {e}") from e

    def _load_pretrained_llm(self, model_identifier: str) -> Tuple[Optional[nn.Module], Optional[Any]]:
        """Load a pretrained language model and its tokenizer.
        
        This method loads a Hugging Face model and tokenizer based on the provided identifier.
        For reward models accessed via API, it returns (None, None).
        
        Args:
            model_identifier: Either a model name (e.g., "google/gemma-3-270m-it") or "reward_model"
            
        Returns:
            A tuple containing:
                - model: Loaded PyTorch model (or None for reward model)
                - tokenizer: Corresponding tokenizer (or None for reward model)
                
        Raises:
            ValueError: If model loading fails
        """
        if model_identifier == "reward_model":
            self.logger.info("Using Qwen reward model via API")
            return None, None
            
        try:
            self.logger.info(f"Loading model: {model_identifier}")
            tokenizer = AutoTokenizer.from_pretrained(model_identifier)

            # Set pad_token_id to eos_token_id to prevent warning messages
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id

            model = AutoModelForCausalLM.from_pretrained(model_identifier).to(self.device)

            # Also set the model's generation config to prevent warnings
            if hasattr(model, 'generation_config') and model.generation_config.pad_token_id is None:
                model.generation_config.pad_token_id = tokenizer.eos_token_id

            return model, tokenizer
        except Exception as e:
            error_msg = f"Failed to load model {model_identifier}: {str(e)}"
            self.logger.error(error_msg)
            raise ValueError(error_msg)
            
    def _initialize_value_network(self) -> nn.Module:
        """Initialize the value network for advantage estimation."""
        value_net_cfg = self.config["models"]["value_network"]
        self.logger.debug(f"Initializing value network with config: {value_net_cfg}")
        
        return nn.Sequential(
            nn.Linear(value_net_cfg["input_size"], value_net_cfg["hidden_size"]),
            nn.ReLU(),
            nn.Linear(value_net_cfg["hidden_size"], 1)
        ).to(self.device)
        
    def _initialize_optimizer(self, parameters: Union[nn.Parameter, List[nn.Parameter]]) -> optim.Optimizer:
        """Initialize the Adam optimizer for model training."""
        # Get optimizer config from training_params if it exists, otherwise use defaults
        optimizer_config = self.config.get("training_params", {}).get("optimizer", {})
        return optim.Adam(
            parameters,
            lr=self.config["training_params"]["learning_rate"],
            betas=optimizer_config.get("betas", (0.9, 0.999)),
            weight_decay=optimizer_config.get("weight_decay", 0.01),
            eps=1e-8  # Add epsilon for numerical stability
        )
        
    def _load_prompt_dataset(self) -> List[Dict[str, str]]:
        """Load and prepare the prompt dataset."""
        data_ingestion = DataIngestion(self.config)
        data_ingestion.download_llm_assets()

        dataset_name = self.config["llm"]["dataset_name"]
        dataset_id_safe = dataset_name.replace("/", "__")
        dataset_path = os.path.join(
            self.config["data_ingestion"]["artifact_dir"], 
            "hf_datasets", 
            dataset_id_safe
        )
        
        dataset = load_from_disk(dataset_path)
        
        if "train" in dataset and "question" in dataset["train"].column_names and "sentence" in dataset["train"].column_names:
            return [
                {"question": item["question"], "sentence": item["sentence"]} 
                for item in dataset["train"]
            ]
        else:
            raise ValueError("Dataset does not contain required 'question' and 'sentence' columns in the 'train' split.")
            
    def _batch_iterator(self, dataset, batch_size):
        """Create batches from the dataset."""
        if isinstance(dataset, list):
            for i in range(0, len(dataset), batch_size):
                yield dataset[i:i + batch_size]
        else:
            # Assuming it's a DataLoader or similar iterable
            yield from dataset
            
    def _compute_advantages(self, rewards: List[float], values: List[float]) -> torch.Tensor:
        """Compute advantages using GAE (Generalized Advantage Estimation)."""
        gamma = self.config["training_params"]["gamma"]
        tau = self.config["training_params"]["tau"]
        advantages = []
        gae = 0
        for i in reversed(range(len(rewards))):
            if i == len(rewards) - 1:  # Last element, no next value
                delta = rewards[i] - values[i]
            else:
                delta = rewards[i] + gamma * values[i+1] - values[i]
            gae = delta + gamma * tau * gae
            advantages.insert(0, gae)
        return torch.tensor(advantages, device=self.device)
        
    def _get_qwen_reward(self, question: str, correct_answer: str, 
                        model_response: str, reward_model_name: str) -> float:
        """Get reward from Qwen model based on the question, correct answer, and model's response."""
        # First try to get API key from environment variable
        api_key = os.getenv("OPENAI_API_KEY")
        
        # If not in environment, try to get from config
        if not api_key and 'api' in self.config and 'openai_api_key' in self.config['api']:
            api_key = self.config['api']['openai_api_key']
        
        if not api_key:
            raise ValueError("OpenAI API key not found. Please set OPENAI_API_KEY environment variable or add it to the config file under api.openai_api_key")
        
        # Get API config with defaults
        api_config = self.config.get("api", {})
        base_url = api_config.get("base_url", "https://api.openai.com/v1")
        
        client = OpenAI(
            base_url=base_url,
            api_key=api_key
        )
        
        # Construct a more explicit and structured prompt
        prompt = {
            "role": "user",
            "content": [
                {"type": "text", "text": "You are an expert evaluator. Rate the model's response based on the following criteria:"},
                {"type": "text", "text": "\n\nQUESTION: " + str(question)},
                {"type": "text", "text": "\n\nEXPECTED ANSWER: " + str(correct_answer)},
                {"type": "text", "text": "\n\nMODEL'S RESPONSE: " + str(model_response)},
                {"type": "text", "text": "\n\nINSTRUCTIONS:"},
                {"type": "text", "text": "\n1. Rate the response from 0 to 10 where 10 is perfect."},
                {"type": "text", "text": "\n2. Consider if the response is factually correct and relevant to the question."},
                {"type": "text", "text": "\n3. Your response must be a single number between 0 and 10, with one decimal place (e.g., 7.5)."},
                {"type": "text", "text": "\n4. Do not include any other text or explanation."},
                {"type": "text", "text": "\n\nRATING: "}
            ]
        }
        
        # Use the structured prompt
        messages = [prompt]
        
        try:
            # Get API configuration
            api_config = self.config["api"]
            max_retries = api_config["max_retries"]
            retry_delay = api_config["retry_delay"]
            completion = None
            
            for attempt in range(max_retries):
                try:
                    # Try both response formats
                    try:
                        # Try the standard chat completion first
                        completion = client.chat.completions.create(
                            model=reward_model_name,
                            messages=messages,
                            temperature=api_config["temperature"],
                            top_p=api_config["top_p"],
                            max_tokens=api_config["max_tokens"],
                            stream=False,
                            extra_body={
                                "chat_template_kwargs": {
                                    "thinking": api_config["thinking_enabled"],
                                    "reasoning": api_config["reasoning_enabled"]
                                }
                            }
                        )
                    except Exception as e:
                        self.logger.debug(f"Standard API call failed, trying alternative format: {str(e)}")
                        # Try alternative format with response_format
                        completion = client.chat.completions.create(
                            model=reward_model_name,
                            messages=messages,
                            temperature=api_config["temperature"],
                            response_format={"type": "text"},
                            max_tokens=api_config["max_tokens"],
                            extra_body={
                                "chat_template_kwargs": {
                                    "thinking": api_config["thinking_enabled"],
                                    "reasoning": api_config["reasoning_enabled"]
                                }
                            }
                        )
                    break  # If successful, exit the retry loop
                except Exception as e:
                    if attempt == max_retries - 1:  # Last attempt
                        self.logger.error(f"Failed to get response from Qwen API after {max_retries} attempts: {str(e)}")
                        return 0.0  # Return 0 for failed API calls
                    self.logger.warning(f"API call failed (attempt {attempt + 1}/{max_retries}), retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
            
            self.qwen_api_call_count += 1
            if self.qwen_api_call_count >= api_config["rate_limit_count"]:
                pause_duration = api_config["rate_limit_pause"]
                self.logger.info(f"Pausing for {pause_duration} seconds to respect Qwen API rate limits...")
                time.sleep(pause_duration)
                self.qwen_api_call_count = 0

            # Check if we have a valid response
            if not hasattr(completion, 'choices') or not completion.choices:
                self.logger.warning(f"No choices in Qwen API response. Full completion: {completion}")
                return 0.0  # Return 0 for invalid response format
                
            first_choice = completion.choices[0]
            
            # Try different ways to access the response content
            if hasattr(first_choice, 'message') and hasattr(first_choice.message, 'content'):
                reward_text = first_choice.message.content
            elif hasattr(first_choice, 'text'):  # Some APIs return 'text' instead of 'message.content'
                reward_text = first_choice.text
            elif hasattr(first_choice, 'delta') and hasattr(first_choice.delta, 'content'):  # For streaming responses
                reward_text = first_choice.delta.content
            else:
                self.logger.warning(f"Could not find response content in completion. Available attributes:")
                self.logger.debug(f"First choice: {dir(first_choice)}")
                if hasattr(first_choice, 'message'):
                    self.logger.debug(f"Message attributes: {dir(first_choice.message)}")
                return 0.0  # Return 0 when response content cannot be found

            # Log the raw response for debugging (only to file)
            self.logger.debug(f"Qwen API response: {reward_text}")

            if reward_text is None:
                self.logger.warning(f"Received None response from Qwen API")
                self.logger.debug("Available attributes in message:", dir(first_choice.message))
                return 0.0  # Return 0 for None response
                
            # Clean and extract the first number from the response
            import re
            
            # Try to find a number with optional decimal point
            number_match = re.search(r'\d+(?:\.\d+)?', reward_text)
            
            if number_match:
                try:
                    reward = float(number_match.group())
                    reward = max(0.0, min(10.0, reward))  # Clamp between 0 and 10
                    self.logger.debug(f"Successfully extracted reward: {reward}")
                except (ValueError, TypeError) as e:
                    self.logger.warning(f"Error converting reward to float: {e}")
                    reward = 0.0  # Return 0 for conversion errors
            else:
                self.logger.warning(f"Could not extract numeric reward from response. Using 0.0 as reward.")
                reward = 0.0  # Return 0 when no numeric value can be extracted
            
            return reward
            
        except Exception as e:
            self.logger.error(f"Error in get_qwen_reward: {str(e)}", exc_info=True)
            return self.config["training_params"]["default_reward"]  # Use default reward on error

    def _log_metrics(self, average_reward: float, epoch: int):
        """Log training metrics."""
        self.logger.info(f"Epoch: {epoch}, Average Reward: {average_reward}")
        
    def _save_model(self, model, path: str):
        """Save the model to the specified path."""
        model.save_pretrained(path)
        self.logger.info(f"Model saved to {path}")
        
    def run(self):
        """Run the PPO training loop."""
        self.logger.info("Starting PPO training...")
        
        # Initialize models and components
        policy_llm, policy_tokenizer = self._load_pretrained_llm(
            self.config["models"]["policy_model"]
        )
        reward_model_name = self.config["models"]["reward_model"]
        value_function = self._initialize_value_network()
        
        # Initialize optimizer
        optimizer = self._initialize_optimizer(
            list(policy_llm.parameters()) + list(value_function.parameters())
        )
        
        # Load dataset
        prompt_dataset = self._load_prompt_dataset()
        
        # Training loop
        training_params = self.config["training_params"]
        num_epochs = training_params["num_epochs"]
        mini_batch_size = training_params["mini_batch_size"]
        ppo_mini_epochs = training_params["ppo_mini_epochs"]
        ppo_update_steps = training_params["ppo_update_steps"]
        ppo_clip_epsilon = training_params["ppo_clip_epsilon"]
        value_coef = training_params["value_coef"]
        
        for epoch in range(num_epochs):
            # Collect rollout data
            rollouts = []
            for item_batch in self._batch_iterator(prompt_dataset, mini_batch_size):
                # item_batch will be a list of dictionaries, e.g., [{'question': '...', 'sentence': '...'}]
                
                # Construct prompts for policy LLM generation
                prompts_for_policy_llm = [item["question"] + " " + item["sentence"] for item in item_batch]

                # Generate responses from policy LLM
                inputs = policy_tokenizer(prompts_for_policy_llm, return_tensors="pt", padding=True, truncation=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}  # Move inputs to same device as model
                responses_ids = policy_llm.generate(
                    **inputs,
                    max_new_tokens=self.config["llm"]["max_new_tokens"]
                )
                responses = policy_tokenizer.batch_decode(responses_ids, skip_special_tokens=True)
                
                # Compute rewards using reward LLM
                rewards = []
                for i, response in enumerate(responses):
                    question = item_batch[i]['question']
                    correct_answer = item_batch[i]['sentence']

                    self.logger.debug(f"Evaluating Response {i+1}")
                    self.logger.debug(f"Question: {question}")
                    self.logger.debug(f"Expected Answer: {correct_answer}")
                    self.logger.debug(f"Model's Response: {response}")

                    reward = self._get_qwen_reward(question, correct_answer, response, reward_model_name)
                    rewards.append(reward)

                    # Print reward value to console for monitoring
                    print(f"Response {i+1} reward: {reward}/10")
                    self.logger.info(f"Response {i+1} assigned reward: {reward}/10")
                
                # Get state embeddings and compute values
                with torch.no_grad():
                    state_embeddings = policy_llm.get_input_embeddings()(inputs['input_ids']).mean(dim=1)
                    values = value_function(state_embeddings)
                
                # Ensure rewards and values are tensors and on the same device
                rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=values.device)
                values_tensor = values.squeeze(-1)

                # Ensure tensors have the same length
                min_len = min(len(rewards_tensor), len(values_tensor))
                rewards_tensor = rewards_tensor[:min_len]
                values_tensor = values_tensor[:min_len]

                # Compute advantages
                advantages = self._compute_advantages(rewards_tensor.tolist(), values_tensor.tolist())
                
                rollouts.append({
                    "prompts": prompts_for_policy_llm,
                    "responses": responses,
                    "advantages": advantages,
                    "rewards": rewards_tensor
                })
            
            # PPO update loop
            for _ in range(ppo_mini_epochs):
                # Create a DataLoader for rollouts to handle batching
                rollout_dataloader = self._batch_iterator(rollouts, mini_batch_size)
                for rollout_batch_data in rollout_dataloader:
                    # Unpack the batch data - rollout_batch_data is a list of rollout dictionaries
                    prompts_batch = []
                    responses_batch = []
                    advantages_list = []
                    rewards_list = []

                    for rollout in rollout_batch_data:
                        prompts_batch.extend(rollout["prompts"])
                        responses_batch.extend(rollout["responses"])
                        advantages_list.append(rollout["advantages"])
                        rewards_list.append(rollout["rewards"])

                    # Concatenate advantages and rewards tensors and ensure they're on the correct device
                    advantages_batch = torch.cat(advantages_list, dim=0).to(self.device)
                    rewards_batch = torch.cat(rewards_list, dim=0).to(self.device)

                    # Compute old log probabilities
                    # This is still a simplified approach and needs proper PPO log_prob calculation
                    # For a more accurate PPO, you'd need to calculate log_probs of actions taken
                    # under the *old* policy, which requires storing the old policy's output distributions.
                    # Here, we're re-calculating log_probs of the generated responses.
                    old_log_probs_inputs = policy_tokenizer(responses_batch, return_tensors="pt", padding=True, truncation=True)
                    old_log_probs_inputs = {k: v.to(self.device) for k, v in old_log_probs_inputs.items()}  # Move inputs to same device as model
                    with torch.no_grad():
                        old_logits = policy_llm(**old_log_probs_inputs).logits
                        # Select log probabilities of the generated tokens
                        # This is a placeholder and needs to be refined for actual PPO
                        old_log_probs = torch.gather(old_logits.log_softmax(dim=-1), -1, old_log_probs_inputs["input_ids"].unsqueeze(-1)).squeeze(-1).mean(dim=-1)

                    # Policy update
                    for _ in range(ppo_update_steps):
                        # Compute new log probabilities
                        new_log_probs_inputs = policy_tokenizer(responses_batch, return_tensors="pt", padding=True, truncation=True)
                        new_log_probs_inputs = {k: v.to(self.device) for k, v in new_log_probs_inputs.items()}  # Move inputs to same device as model
                        new_logits = policy_llm(**new_log_probs_inputs).logits
                        new_log_probs = torch.gather(new_logits.log_softmax(dim=-1), -1, new_log_probs_inputs["input_ids"].unsqueeze(-1)).squeeze(-1).mean(dim=-1)
                        
                        # PPO objective
                        ratios = torch.exp(new_log_probs - old_log_probs)
                        surrogate1 = ratios * advantages_batch
                        surrogate2 = torch.clamp(ratios, 1 - ppo_clip_epsilon, 1 + ppo_clip_epsilon) * advantages_batch
                        policy_loss = -torch.min(surrogate1, surrogate2).mean()
                        
                        # Value function loss
                        value_inputs = policy_tokenizer(prompts_batch, return_tensors="pt", padding=True, truncation=True)
                        value_inputs = {k: v.to(self.device) for k, v in value_inputs.items()}  # Move inputs to same device as model
                        current_values = value_function(policy_llm.get_input_embeddings()(value_inputs['input_ids']).mean(dim=1))
                        value_loss = torch.nn.functional.mse_loss(current_values.squeeze(-1), rewards_batch)
                        
                        # Total loss
                        total_loss = policy_loss + value_coef * value_loss
                        
                        # Backprop and update
                        optimizer.zero_grad()
                        total_loss.backward()
                        optimizer.step()
        
            # Log metrics
            avg_reward = np.mean([r['rewards'].mean().item() for r in rollouts])
            self._log_metrics(average_reward=avg_reward, epoch=epoch)

        # Save fine-tuned model
        model_save_name = self.config["models"].get("save_model_name", "fine_tuned_model")
        self._save_model(policy_llm, model_save_name)

        self.logger.info("Training completed successfully")
        return {"status": "success"}


def main(config_path: str = None):
    """Entry point for running the trainer from command line."""
    trainer = PPOTrainer(config_path)
    return trainer.run()


if __name__ == "__main__":
    # Use default config path or allow override via command line
    import sys
    config_path = sys.argv[1] if len(sys.argv) > 1 else None
    main(config_path)
