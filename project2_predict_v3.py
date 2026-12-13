import argparse
from pathlib import Path
import project2_refine as prev


def messages(expression, style):
    if style != 'scratchpad':
        return prev_original_messages(expression, style)
    instruction = ('Solve the integer expression. Write the intermediate calculations in order, one equation per line. '
                   'For multiplication of two two-digit numbers, multiply the first factor by the ones digit and then by '
                   'the tens digit of the second factor; shift the tens partial product one place and add. '
                   'Finish with exactly one separate line FINAL: followed by the integer answer.')
    return [{'role': 'user', 'content': instruction + '\nExpression: ' + expression}]


prev_original_messages = prev.messages

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--adapter', type=Path, required=True)
    p.add_argument('--style', choices=['scratchpad', 'examples'], required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    prev.messages = messages
    prev.predict(p.parse_args())
