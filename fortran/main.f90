program main
  use iso_fortran_env, only: error_unit
  use iso_c_binding, only: c_char, c_int, c_null_char, c_null_ptr, c_ptr
  use, intrinsic :: ieee_arithmetic
  use ukmc
  use ukmc_io
  implicit none
  ! Some Fortran runtimes return IOSTAT=0 when a buffered stdout write fails.
  ! Use the standard C stream for all CSV output, including the final flush.
  interface
    integer(c_int) function puts(text) bind(C, name='puts')
      import c_char, c_int
      character(kind=c_char), intent(in) :: text(*)
    end function
    integer(c_int) function fflush(stream) bind(C, name='fflush')
      import c_ptr, c_int
      type(c_ptr), value :: stream
    end function
  end interface
  class(model_t), allocatable :: model
  type(engine_t) :: engine
  integer(i8) :: steps, seed
  integer(i8), allocatable :: state(:)
  integer :: argc, i, length
  real(dp) :: until
  character(:), allocatable :: arg
  character(kind=c_char,len=:), allocatable :: header
  argc = command_argument_count()
  call require(argc >= 1 .and. argc <= 4, 'usage: ukmc-fortran MODEL [STEPS [SEED [UNTIL]]]')
  call argument(1, arg)
  call load_model(arg, model)
  steps = 1000_i8
  seed = 1_i8
  until = infinity()
  if (argc >= 2) then
    call argument(2, arg)
    steps = parse_integer(arg)
  end if
  if (argc >= 3) then
    call argument(3, arg)
    seed = parse_integer(arg)
  end if
  if (argc >= 4) then
    call argument(4, arg)
    until = parse_number(arg)
    call require(ieee_is_finite(until) .and. until >= 0.0_dp, 'invalid time limit')
  end if
  call engine%seed(seed)
  state = model%state()
  allocate(character(kind=c_char,len=32 + 26*size(state,kind=i8)) :: header)
  write(header, '("step,time,event,x,y,z",*(:,",state",i0))') (i-1, i=1,size(state))
  call emit_line(header)
  call engine%run(model, steps, until, output)
  call require(fflush(c_null_ptr) == 0, 'trajectory flush failed')
  write(error_unit, '(a,a,a,i0,a,es25.17e3)') 'status=',trim(engine%status),' events=',engine%steps,' time=',engine%time
contains
  subroutine argument(index, value)
    integer, intent(in) :: index
    character(:), allocatable, intent(out) :: value
    call get_command_argument(index, length=length)
    allocate(character(length) :: value)
    call get_command_argument(index, value)
  end subroutine
  subroutine output(row)
    type(record_t), intent(in) :: row
    ! Four ES25.17E3 fields, two integers, then one comma and int64 per state.
    character(kind=c_char,len=160 + 21*size(row%state,kind=i8)) :: line
    write(line, '(i0,",",es25.17e3,",",i0,3(",",es25.17e3),*(:,",",i0))') row%step,row%time,row%event,row%xyz,row%state
    call emit_line(line)
  end subroutine
  subroutine emit_line(line)
    character(kind=c_char,len=*), intent(in) :: line
    call require(puts(trim(line)//c_null_char) >= 0, 'trajectory write failed')
  end subroutine
end program
