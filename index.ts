import { tool } from "@langchain/core/tools";
import {
  END,
  MessagesAnnotation,
  START,
  StateGraph,
} from "@langchain/langgraph";
import { ToolNode, toolsCondition } from "@langchain/langgraph/prebuilt";
import { ChatOpenAI } from "@langchain/openai";
import { HumanMessage, SystemMessage } from "langchain";
import readline from "readline/promises";
import * as z from "zod";

const model = new ChatOpenAI({ model: "gpt-5.6-luna" });

const add = tool(
  ({ a, b }) => {
    console.log(`Executing add(${a}, ${b})`);
    return a + b;
  },
  {
    name: "add",
    description: "Add two numbers together",
    schema: z.object({
      a: z.number().describe("First number"),
      b: z.number().describe("Second number"),
    }),
  },
);

const multiply = tool(
  ({ a, b }) => {
    console.log(`Executing multiply(${a}, ${b})`);
    return a * b;
  },
  {
    name: "multiply",
    description: "Multiply two numbers together",
    schema: z.object({
      a: z.number().describe("First number"),
      b: z.number().describe("Second number"),
    }),
  },
);

const toolsByName = {
  [add.name]: add,
  [multiply.name]: multiply,
};

const tools = Object.values(toolsByName);
const modelWithTools = model.bindTools(tools);

// Define llm node
async function callLLM(state: typeof MessagesAnnotation.State) {
  // console.log("Calling LLM", state)
  const data = await modelWithTools.invoke([
    new SystemMessage(`You are a helpful assistant.

You have access to an add tool.

IMPORTANT RULES:
1. Whenever the user asks you to add two or more numbers,
   you MUST call the add tool.
2. Never calculate addition yourself.
3. For normal conversational questions, respond normally.`),
    ...state.messages,
  ]);

  // console.log({ data })
  return {
    messages: [data],
  };
}

const toolNode = new ToolNode(tools);

const workflow = new StateGraph(MessagesAnnotation)
  .addNode("agent", callLLM)
  .addNode("tools", toolNode)
  .addEdge(START, "agent")
  .addConditionalEdges("agent", toolsCondition)
  .addEdge("tools", "agent");

const app = workflow.compile();
async function main() {
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });
  let conversations: any[] = [];
  while (true) {
    const question = await rl.question("You:\n");
    // console.log(question)

    if (question == "bye") {
      break;
    }
    const finalState = await app.invoke({
      messages: [...conversations, new HumanMessage(question)],
    });
    conversations = finalState.messages;
    console.log(
      "AI:",
      (finalState.messages.at(-1)?.content[0] as { text: string }).text,
    );
  }
  rl.close();
}

void main();
