"""Offline tests. No model service or sandbox required."""
import unittest
from .run import AsyncReactAgent, ZeroShotReactPrompt
from .compat import parse, final_tags

BLOCK = "\x60\x60\x60python\nprint(1)\n\x60\x60\x60"
ACTION = "Action: python_code_sandbox\n"
SHORT = ACTION + BLOCK
STANDARD = ACTION + "Action Input:\n" + BLOCK


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.native = AsyncReactAgent(prompt_template=ZeroShotReactPrompt())._parse_output

    def test_preserve(self):
        obj = self.native(STANDARD)
        new, mode = parse(STANDARD, self.native)
        self.assertEqual(mode,"native")
        self.assertEqual((new.tool,new.tool_input,new.raw_output),(obj.tool,obj.tool_input,obj.raw_output))

    def test_variations(self):
        for raw in (SHORT,SHORT.replace("\n","\r\n"),STANDARD.replace("Input:","Input :"),
                    SHORT.replace("python\n","Py \n"),SHORT.replace("\x60","~"),
                    SHORT.replace("Action:","  Action :  ")):
            with self.subTest(raw=raw):
                result, mode = parse(raw,self.native)
                self.assertEqual(result.tool_input,self.native(STANDARD).tool_input)
                self.assertEqual(mode,"normalized")

    def test_ambiguity(self):
        for raw in ("@x[1]\n"+SHORT, "Demonstration:\n"+SHORT, BLOCK, "Example:\n"+SHORT, "For instance:\n"+STANDARD,
                    "Final Answer: @x[1]\n"+SHORT,SHORT+"\nFinal Answer: @x[1]",
                    SHORT+"\n"+BLOCK,SHORT+"\n"+SHORT,STANDARD+"\n"+STANDARD,
                    SHORT.replace("python_code_sandbox","shell"),
                    STANDARD.replace("python_code_sandbox","shell"),SHORT[:-1],
                    SHORT.replace("print(1)"," "),SHORT+"\nI think this is correct.",
                    "Observation: 42\n"+STANDARD, "Explanation Action: python_code_sandbox\n"+BLOCK):
            with self.subTest(raw=raw),self.assertRaises(ValueError):
                parse(raw,self.native)

    def test_stop(self):
        result,kind=parse(SHORT+"\nObservation: @x[42]\nFinal Answer: @x[42]",self.native)
        self.assertEqual(kind,"normalized")
        self.assertNotIn("42",result.raw_output)
        self.assertEqual(final_tags("Observation: @x[42]","@x[value]"),"")

    def test_final(self):
        for raw in ("Final Answer: @x[value]", "Example: @x[17]", BLOCK+"\n@x[1]",
                    "Final Answer: @x[{value}]", "Final Answer: @x[2] @x[3]"):
            self.assertEqual(final_tags(raw,"@x[value]"),"")
        self.assertEqual(final_tags("Thought: @x[3]\nFinal Answer: @x[4]","@x[value]"),"@x[4]")
        self.assertEqual(final_tags("Final Answer: @x[column]","@x[column]",[{"text":"column\n1"}]),"@x[column]")
        self.assertEqual(final_tags("Final Answer: @x[column]","@x[column]",[{"text":"STDERR column"}]),"")

if __name__=="__main__":
    unittest.main()
