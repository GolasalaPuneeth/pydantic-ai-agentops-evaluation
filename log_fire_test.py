import logfire
logfire.configure()

# logfire made successful connections

with logfire.span('greeting'):
    logfire.info('Hello, {name}!', name='world')