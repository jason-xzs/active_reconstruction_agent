"""Receive SSE progress, but publish tool calls only after a terminal response."""
from runtime.response_protocol import ResponseServiceError, normalize_response, sdk_stream_service_error


def terminal_response(client, request, on_event=None):
    completed = False
    try:
        with client.responses.stream(**request) as stream:
            for event in stream:
                if on_event is not None: on_event(event.type)
                if event.type in ('response.failed', 'response.incomplete'):
                    normalize_response(event.response.model_dump(exclude_none=True))
                elif event.type == 'error':
                    raise ResponseServiceError({'code': getattr(event, 'code', None)})
                elif event.type == 'response.completed':
                    completed = True
            if not completed:
                raise ResponseServiceError({'code': 'stream_ended_without_terminal',
                                            'type': 'service_unavailable_error'})
            response = stream.get_final_response()
            normalize_response(response.model_dump(exclude_none=True))
            return response
    except Exception as error:
        service=sdk_stream_service_error(error)
        if service is not None:raise service from None
        raise
