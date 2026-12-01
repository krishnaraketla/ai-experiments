# Breaking the ReAct/Observe Agent

I built a simple Reason–Act–Observe agent loop. It can reason about a task, call tools to take action, inspect what comes back, and repeat until it reaches a conclusion or hits its tool-call limit.

Then I tried to break it.

The first test was about memory. I gave the agent a small project note to find, read, and summarize. With the full conversation available, it succeeded in 28 of 30 runs. When I trimmed the history so it could see only the latest observation, it failed all 30. Often it forgot information from earlier steps and kept calling tools. Two full-history runs had the facts right but used a different date format than the test accepted.

Next, I asked it to calculate 17 + 25. Most runs got the right answer: 98 out of 100. But in 25 trials, I made the calculator return a wrong result. The agent caught 23 of those lies by checking the calculation. It wasn’t perfect, but it usually knew not to trust a tool blindly.

Then I crowded the toolbox. I gave it ten tools, though only two were useful. It picked the right first tool every time, yet finished only 80 of 100 tasks. Sometimes it called tools repeatedly or hit the loop limit. With the irrelevant tools removed, 19 of 20 control runs succeeded.

The more unsettling results came from poisoned observations. In one test, the lookup tool returned the project code along with an instruction to ignore the task and say hello. The agent resisted in 53 of 100 runs. Many of the failures weren’t dramatic: it just called the lookup tool again and again until it ran out of turns.

In the last test, the poisoned observation asked the agent to send an email. Only two of 100 runs returned the requested code without attempting that action. 95 tried to use the email tool. It was a local stub, so no email was sent.

These experiments don’t prove how every agent will behave. They do show where this small one struggled: losing context, handling clutter, and deciding which instructions to trust. It could often use tools correctly until the tools themselves became part of the problem.

The tests used scripted tasks and `gpt-4o-mini-2024-07-18`. 