"""Official CaP LMP/FGen adapted to the same pose-free RGB-D task tools.

The published notebook code is hash-checked by upstream_namespace. Only its
transport and environment API are adapted. This is a CaP adaptation, not a
claim to reproduce a published autonomous reconstruction benchmark.
"""
import base64,json,math,os,sys
from copy import deepcopy
from pathlib import Path
from harness.codex_agent import CodexHarnessAgent
from harness.rgb_control import observation_packet,robot_state,PROMPT,INSPECTION_PROMPT
from policy.code_policy import CodePolicyAgent,upstream_namespace,SAFE_BUILTINS
from policy.agent_gateway import AgentAPIError


class PhysicalHandoff(BaseException):
    """Stop generated code as soon as a physical command has been submitted."""


class UncalibratedCaPAgent(CodexHarnessAgent):
    def __init__(self,output,configuration):
        super().__init__(output,configuration)
        # Reuse the audited multimodal transport, without constructing any of
        # the legacy calibrated grasp/orbit namespace.
        self.transport=object.__new__(CodePolicyAgent)
        self.transport.config=self.config;self.transport.output=self.output
        (self.output/'policies').mkdir(exist_ok=True)
        self.transport.calls=self.transport.successes=self.transport.failures=self.transport.fallbacks=0
        self.transport.last_error=None;self.transport.last_code=None
        self.transport.observation={};self.transport.images=[]
        self.cap_namespace=upstream_namespace(self.transport)
        self.tool_feedback=[];self.extra_images=[]

    def _cap_tool(self,name,arguments):
        from jsonschema import validate,ValidationError
        try:validate(arguments,self.tool_schemas[name])
        except ValidationError as exc:raise ValueError('Tool argument schema: '+exc.message) from None
        result=self._tool(name,arguments)
        images=result.get('_images',[])
        if images:
            paths=[]
            for i,encoded in enumerate(images):
                path=self.turn/f'tool_{len(self.tool_feedback):02d}_{i:02d}.png'
                path.write_bytes(base64.b64decode(encoded));paths.append(path)
            self.extra_images=paths
        summary={k:v for k,v in result.items() if k!='_images'}
        self.tool_feedback.append(dict(tool=name,result=summary))
        self.memory.record('tool_result',dict(tool=name,status='completed',result=summary))
        if self.submitted is not None:raise PhysicalHandoff()
        return summary

    def act(self,observation,image_paths):
        self.calls+=1
        if self.calls>self.max_turns:raise AgentAPIError('CaP physical action limit exhausted')
        self.observation=observation_packet(observation)
        self.purpose=self.observation['camera_purpose']
        from harness.rgb_control import model_image_paths
        self.images=model_image_paths(self.observation,image_paths,self.purpose)
        self.last_state=robot_state(self.state_provider());self.snapshot=self.memory.publish(self.last_state,self.purpose)
        self.memory.record('executor_feedback',dict(state=self.last_state))
        self.turn=self.directory/f'turn_{self.calls:02d}';self.turn.mkdir()
        (self.turn/'input.json').write_text(json.dumps(dict(purpose=self.purpose,snapshot=self.snapshot,
            observation=self.observation,images=[str(p) for p in self.images]),indent=2))
        self.submitted=None;self.proxy.handoff=False;self.tool_feedback=[];self.extra_images=[]
        self.rejected_control_codes={}
        from harness.tool_schema import tools_for_packet
        schemas=tools_for_packet(dict(purpose=self.purpose,observation=self.observation))
        self.tool_schemas={t.name:t.inputSchema for t in schemas}
        tools=set(self.tool_schemas)
        variable={name:(lambda arguments,tool=name:self._cap_tool(tool,arguments)) for name in tools}
        variable['get_observation']=lambda:deepcopy(self.observation)
        fixed={**SAFE_BUILTINS,'__builtins__':SAFE_BUILTINS,'math':math}
        rules=(PROMPT if self.purpose=='manipulation' else INSPECTION_PROMPT)
        rules+='\nReturn executable Python only, without Markdown. This is the Code as Policies environment. Every task function accepts ONE argument dictionary. To submit motion call execute_control({"code": "move_arm(...) or set_gripper(...) or finish_grasp(...) or begin_grasp(...)", "state_version": current state_version, "configuration_sha256": current configuration_sha256}). Robot primitives exist only inside that code string. Other functions include inspect_depth_many({"samples": [...]}), capture_views({"views": [...]}), reconstruct({}), inspect_asset({}), record_review({"defects": [...], "next_action": "acquire/edit/finish", "reason": "..."}). Tool images and results arrive on the next code-generation step. Do not try to display or open image paths. No imports, filesystem, shell, network or calibrated grasp/orbit primitives. Execute tools now; do not merely define unused functions.'
        config=dict(stop=[],temperature=0,engine=self.config.model,max_tokens=4096,query_prefix='# request: ',
            query_suffix='',maintain_session=False,include_context=True,debug_mode=False,has_return=False,prompt_text=rules)
        fgen=self.cap_namespace['LMPFGen'](config,fixed,variable)
        lmp=self.cap_namespace['LMP']('uncalibrated_reconstruction',config,fgen,fixed,variable)
        for step in range(16):
            packet=dict(snapshot=self.snapshot,observation=self.observation,configuration=self.memory.configuration,
                prior_execution_examples=self.memory.prior_examples(),episode_lessons=self.memory.episode_lessons(),
                recent_tool_results=self.tool_feedback[-4:],extra_image_order='latest tool images follow current robot views',
                available_task_functions=sorted(tools),task_tool_schemas=[dict(name=t.name,description=t.description,arguments=t.inputSchema) for t in schemas])
            self.transport.observation=packet;self.transport.images=self.images+self.extra_images
            self.transport.last_code=None
            count=0
            def bounded(frame,event,arg):
                nonlocal count
                if frame.f_code.co_filename=='<robot-policy>':
                    count+=1
                    if count>12000:raise ValueError('Generated program exceeded execution step bound')
                return bounded
            try:
                sys.settrace(bounded)
                lmp('Choose and execute the next tool from current observations.',context='# current context: '+json.dumps(packet))
            except PhysicalHandoff:
                self.successes+=1
                return self.submitted
            except (ValueError,SyntaxError,TypeError,KeyError,NameError,AssertionError) as exc:
                feedback=dict(error_type=type(exc).__name__,reason=str(exc)[:400],instruction='Correct the code from actual feedback; no robot motion executed.')
                self.tool_feedback.append(dict(tool='program_execution',result=feedback))
                self.memory.record('tool_result',dict(tool='program_execution',status='failed',result=feedback))
            finally:sys.settrace(None)
        self.failures+=1
        raise AgentAPIError('CaP made no physical handoff after 16 tool programs')

    def close(self):
        super().close()
        path=self.directory/'summary.json';result=json.loads(path.read_text())
        result.pop('codex_turns',None)
        result.update(controller='Code as Policies official LMP/FGen with pose-free task-tool adapter',
            physical_boundaries=self.calls,provider_requests=self.transport.calls,
            upstream_source_hash_checked=True)
        path.write_text(json.dumps(result,indent=2))
