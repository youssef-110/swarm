# Presenting Swarm

## Before you go on

1. Plug in the laptop and close heavy programs: the demo needs about 4 GB of free memory.
2. Double-click `start.command` (Mac), or run `.venv\Scripts\python -m swarm.demo` (Windows). The page opens by itself.
3. Ask the lighthouse question once and let it finish. This warms everything up, and Swarm remembers the answer, so it can prove later that a failure changed nothing.
4. The model is already on the disk, so the demo on one laptop needs no internet.

## The demo, about three minutes

| Do | Say |
|---|---|
| Show the page | "This is one AI model. It is cut into 28 blocks, and no machine here holds all of them." |
| Turn on **Slow motion**, ask "Why is the sky blue?" | "A word goes in, becomes 1,024 numbers, and passes through every machine. What comes out is the next word. Then it starts again, once for every word." |
| Press **Stop**, turn slow motion off, ask the lighthouse question | "At full speed that happens about 20 times a second." |
| Press **Unplug** on a machine in the middle of the story | "One machine is gone, and its blocks have no home. The others load them, read the text so far once, and go on." |
| Wait for the end | "The coloured mark is where it broke. Same answer, word for word, as the run where nothing failed." |

The unplugged machine dials back in after a few seconds and gets blocks again with the next question, so you can repeat this as often as you like.

## With real laptops

Prepare each laptop the day before: clone the project, install it (README, "Quick start"), and run `hf download Qwen/Qwen3-0.6B` in its environment, so it does not download during the talk.

On your laptop, start with `./start.command --nodes 1 --even`. Click **Connect a laptop**, copy the command and send it to your teammate. `--even` gives every machine the same number of blocks; without it a fast laptop takes nearly all of them. Then close a lid instead of pressing Unplug: Swarm notices after about 5 seconds.

Test this in the real room. If the Wi-Fi blocks laptops from reaching each other, use a phone hotspot.

## Questions you may get

- **Why not run it on one machine?** This small model would fit. Models people use every day need hundreds of gigabytes, so they have to be split. The small one makes the same idea visible on a laptop.
- **Is it faster with more machines?** No, for one question it is a bit slower, because the numbers travel. The gain is memory and surviving failures.
- **How can the answer be identical?** The model always picks the most likely next word (greedy decoding), so replaying the same text leads to the same words. We measured this in full precision (float32); in half precision, 3 of 5 answers differed after a failure, because rounding can tip a close choice.
- **What if the coordinator fails?** Then everything stops. It is the single point of failure, and a second coordinator would be the next step.
- **Is it private?** Every machine in the group can read what it works on, and the connection is not encrypted yet. So only machines you trust may join, with a secret key.
- **What is new compared to Petals or exo?** See "Related work" in the README.

## If something goes wrong

- *"No contact with the coordinator"*: start `start.command` again. The page reconnects by itself.
- *"Address already in use"*: an old copy is still running. Close its terminal window, or add `--port 50052 --ui-port 8081`.
- *"Too little memory"*: close other programs and start again.
