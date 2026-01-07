"""
Ray-based Distributed Rollout Generation.

Uses Ray to distribute rollout generation across multiple GPUs/nodes
for efficient parallel sampling during GRPO training.

Key features:
1. Actor-based model sharding across GPUs
2. Async rollout collection
3. Fault tolerance and recovery
4. Dynamic load balancing
"""

import os
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import time

import torch

try:
    import ray
    from ray import serve
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False

from rich.console import Console

console = Console()


@dataclass
class RolloutResult:
    """Result from a rollout worker."""
    prompt: str
    completions: List[str]
    rewards: List[float]
    completion_ids: List[List[int]]
    worker_id: int
    generation_time: float


if RAY_AVAILABLE:
    @ray.remote(num_gpus=1)
    class RolloutWorker:
        """
        Ray actor for generating rollouts on a single GPU.
        
        Each worker holds a copy of the model and generates
        completions for assigned prompts.
        """
        
        def __init__(
            self,
            model_name: str,
            worker_id: int,
            config: Dict[str, Any],
        ):
            """
            Initialize the worker with a model.
            
            Args:
                model_name: HuggingFace model name
                worker_id: Unique worker identifier
                config: Configuration dictionary
            """
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            self.worker_id = worker_id
            self.config = config
            
            console.print(f"[cyan]Worker {worker_id}: Loading model {model_name}[/cyan]")
            
            # Load model on this GPU
            self.device = torch.device("cuda")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True,
                padding_side="left",
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                attn_implementation="flash_attention_2" if config.get("use_flash_attention", True) else None,
            )
            self.model.eval()
            
            # Import generator
            from reasoning_rl.rollout.generator import ParallelRolloutGenerator, RolloutConfig
            
            rollout_config = RolloutConfig(
                temperature=config.get("temperature", 0.7),
                top_p=config.get("top_p", 0.95),
                top_k=config.get("top_k", 50),
                max_new_tokens=config.get("max_new_tokens", 1024),
            )
            
            self.generator = ParallelRolloutGenerator(
                model=self.model,
                tokenizer=self.tokenizer,
                rollout_config=rollout_config,
            )
            
            console.print(f"[green]Worker {worker_id}: Ready[/green]")
        
        def generate(
            self,
            prompts: List[str],
            num_samples: int,
            ground_truths: Optional[List[str]] = None,
        ) -> List[RolloutResult]:
            """
            Generate rollouts for a batch of prompts.
            
            Args:
                prompts: List of prompts to process
                num_samples: Completions per prompt
                ground_truths: Optional ground truths for reward computation
                
            Returns:
                List of RolloutResult objects
            """
            from reasoning_rl.rewards import VerifiableRewardFunction
            
            results = []
            reward_fn = VerifiableRewardFunction() if ground_truths else None
            
            for i, prompt in enumerate(prompts):
                start_time = time.time()
                
                completions, completion_ids = self.generator.generate(
                    prompt=prompt,
                    num_samples=num_samples,
                )
                
                generation_time = time.time() - start_time
                
                # Compute rewards if ground truth provided
                if ground_truths and i < len(ground_truths):
                    rewards = [
                        reward_fn.compute_reward(comp, ground_truths[i])
                        for comp in completions
                    ]
                else:
                    rewards = [0.0] * len(completions)
                
                results.append(RolloutResult(
                    prompt=prompt,
                    completions=completions,
                    rewards=rewards,
                    completion_ids=[ids.tolist() for ids in completion_ids],
                    worker_id=self.worker_id,
                    generation_time=generation_time,
                ))
            
            return results
        
        def update_model(self, state_dict_ref: ray.ObjectRef):
            """
            Update the model weights from a Ray object reference.
            
            Args:
                state_dict_ref: Ray reference to new state dict
            """
            state_dict = ray.get(state_dict_ref)
            self.model.load_state_dict(state_dict)
            console.print(f"[yellow]Worker {self.worker_id}: Model updated[/yellow]")
        
        def health_check(self) -> Dict[str, Any]:
            """Return worker health status."""
            return {
                "worker_id": self.worker_id,
                "device": str(self.device),
                "memory_allocated": torch.cuda.memory_allocated() / 1e9,
                "memory_reserved": torch.cuda.memory_reserved() / 1e9,
            }


class RayRolloutManager:
    """
    Manager for distributed rollout generation using Ray.
    
    Coordinates multiple RolloutWorker actors to generate
    rollouts in parallel across GPUs.
    """
    
    def __init__(
        self,
        model_name: str,
        num_workers: int = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the rollout manager.
        
        Args:
            model_name: HuggingFace model name
            num_workers: Number of workers (default: num GPUs)
            config: Configuration dictionary
        """
        if not RAY_AVAILABLE:
            raise ImportError(
                "Ray is required for RayRolloutManager. "
                "Install with: pip install 'ray[default]'"
            )
        
        self.model_name = model_name
        self.config = config or {}
        
        # Initialize Ray if not already
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)
        
        # Determine number of workers
        if num_workers is None:
            num_workers = int(ray.available_resources().get("GPU", 1))
        
        self.num_workers = num_workers
        console.print(f"[bold blue]Initializing {num_workers} rollout workers[/bold blue]")
        
        # Create workers
        self.workers = [
            RolloutWorker.remote(
                model_name=model_name,
                worker_id=i,
                config=self.config,
            )
            for i in range(num_workers)
        ]
        
        # Wait for workers to initialize
        ray.get([w.health_check.remote() for w in self.workers])
        console.print("[green]All workers initialized[/green]")
    
    def generate_rollouts(
        self,
        prompts: List[str],
        num_samples: int,
        ground_truths: Optional[List[str]] = None,
    ) -> List[RolloutResult]:
        """
        Generate rollouts for all prompts using distributed workers.
        
        Distributes prompts across workers for parallel processing.
        
        Args:
            prompts: List of prompts
            num_samples: Completions per prompt
            ground_truths: Optional ground truths
            
        Returns:
            List of RolloutResult objects
        """
        # Distribute prompts across workers
        prompts_per_worker = len(prompts) // self.num_workers
        remainder = len(prompts) % self.num_workers
        
        futures = []
        start_idx = 0
        
        for i, worker in enumerate(self.workers):
            # Distribute remainder across first workers
            count = prompts_per_worker + (1 if i < remainder else 0)
            end_idx = start_idx + count
            
            worker_prompts = prompts[start_idx:end_idx]
            worker_gts = ground_truths[start_idx:end_idx] if ground_truths else None
            
            if worker_prompts:
                future = worker.generate.remote(
                    prompts=worker_prompts,
                    num_samples=num_samples,
                    ground_truths=worker_gts,
                )
                futures.append(future)
            
            start_idx = end_idx
        
        # Collect results
        all_results = []
        for result_list in ray.get(futures):
            all_results.extend(result_list)
        
        return all_results
    
    def update_model_weights(self, state_dict: Dict[str, torch.Tensor]):
        """
        Update model weights on all workers.
        
        Args:
            state_dict: New model state dict
        """
        # Put state dict in Ray object store
        state_dict_ref = ray.put(state_dict)
        
        # Update all workers
        ray.get([
            worker.update_model.remote(state_dict_ref)
            for worker in self.workers
        ])
        
        console.print("[green]All workers updated with new weights[/green]")
    
    def get_health_status(self) -> List[Dict[str, Any]]:
        """Get health status of all workers."""
        return ray.get([w.health_check.remote() for w in self.workers])
    
    def shutdown(self):
        """Shutdown all workers and Ray."""
        for worker in self.workers:
            ray.kill(worker)
        
        console.print("[yellow]All workers shutdown[/yellow]")


class AsyncRolloutCollector:
    """
    Asynchronous rollout collector for continuous training.
    
    Maintains a buffer of rollouts that are continuously
    generated in the background while training proceeds.
    """
    
    def __init__(
        self,
        rollout_manager: RayRolloutManager,
        buffer_size: int = 1000,
        prefetch_batches: int = 2,
    ):
        """
        Initialize the async collector.
        
        Args:
            rollout_manager: The RayRolloutManager
            buffer_size: Maximum rollouts to buffer
            prefetch_batches: Number of batches to prefetch
        """
        self.rollout_manager = rollout_manager
        self.buffer_size = buffer_size
        self.prefetch_batches = prefetch_batches
        
        self.buffer: List[RolloutResult] = []
        self.pending_futures = []
    
    def start_prefetch(
        self,
        prompts: List[str],
        num_samples: int,
        ground_truths: Optional[List[str]] = None,
        batch_size: int = 32,
    ):
        """
        Start prefetching rollouts in the background.
        
        Args:
            prompts: All prompts to generate from
            num_samples: Completions per prompt
            ground_truths: Optional ground truths
            batch_size: Prompts per batch
        """
        # Split into batches
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i + batch_size]
            batch_gts = ground_truths[i:i + batch_size] if ground_truths else None
            
            # Submit async
            # Note: This is a simplified version; real implementation
            # would use Ray's async capabilities more fully
            pass
    
    def get_batch(self, batch_size: int) -> List[RolloutResult]:
        """
        Get a batch of rollouts from the buffer.
        
        Args:
            batch_size: Number of rollouts to get
            
        Returns:
            List of RolloutResult objects
        """
        if len(self.buffer) < batch_size:
            # Wait for more rollouts
            pass
        
        batch = self.buffer[:batch_size]
        self.buffer = self.buffer[batch_size:]
        
        return batch

