# Joint search with learned observation updates

The primary question is whether a conditional discrete Flow trained on partial household observations can select four pieces of furniture that contain all four target objects. We measure the advantage of preserving dependence within its generated configurations on previously unseen houses.

## Data and prediction timing

SGM samples four rooms, 16 furniture instances and 32 objects. A public search registry divides the objects into eight quartets. Each object has two public legal locations. The eight legal sites within any quartet are distinct. Each world step inspects four randomly selected pieces of furniture completely. A model predicts the next configuration after these inspections and before any new inspection.

Half of the houses have a randomly sampled, persistent household routine. The four objects in each quartet switch jointly between two complementary placements. In the remaining houses each object switches independently with the same single-object transition probability. The hidden initial orientations, dynamics family and actual moves are private. A public redraw occurs after inspections 10, 30 and 60. At a redraw either site is equally likely for each object, even given its entire observed history. At ordinary steps an object's switch probability is 0.1. The public registry and query schedule are chosen independently of private motion.

The splits contain 96 training, 24 validation and 96 held-out test houses. Acquisition uses real SGM scene moves and replays the partial sensor stream into SGMAgent. Test collection follows checkpoint selection. Household IDs label result rows and never enter a model.

## Models

The model combines frozen 48-dimensional LG-VAE public node embeddings with a learned encoder of the last 24 inspection windows for the two legal alternatives. The encoder produces continuous representations for all inventory items before query selection. During prediction the discrete Flow reads these representations, the query and the public redraw flag. Its all-MASK scores come from trainable parameters. A training-only single-object Bayesian filter supplies soft targets there. Partially revealed configurations are supervised by the actual simulated joint placement using the linear MASK-source discrete flow-matching loss. Sampling uses the absorbing path's continuous reveal times. The encoder and denoiser have no external location-probability input.

The random-order autoregressive baseline uses the same encoder, scorer, sampling budget, marginal supervision and training examples. It uses a next-coordinate objective. SGM NEP uses the official HEAT network and SGMAgent graph. Its candidate edge inputs include the same legal alternatives, public inspection features and redraw flag. It receives the same marginal teacher and hard labels, and its validated single-object distributions are sampled independently. These adaptations are reported as NEP on the new task.

## Evaluation

The primary result is four-check all-found success at public redraws in linked households. The independent-household control and ordinary decisions at steps 9, 29 and 59 are also reported. The independent analytical expectation at a redraw under uniform tie breaking is 6.25%. With knowledge of a linked quartet's routine, the best possible expected success is 50%. These are properties of the generator.

All models use the same four-check planner and 1,024 samples per context. The shuffled control independently permutes each object's column within Flow samples at the same context. This preserves the exact empirical single-object distribution. We report found-all success, single-object Top-1, joint and pair Brier scores, and paired differences with household-level bootstrap intervals. Checkpoints are selected on validation joint Brier across both dynamics and decision types. Three training seeds are fixed before evaluation. The result applies to the controlled dynamics defined here.
